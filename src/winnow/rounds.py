"""Synthetic subnet rounds: what the validator seals, what each curator sees, and the scores.

Nothing here talks to the chain. Pulses, blocks and revealed answers come in as plain values,
so the validator builds a round with the same code that recomputes it anywhere.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, cast, overload

import numpy as np

from winnow import eval_b
from winnow.canonical import canonical_json, row_record, rows_hash
from winnow.data import DataError, Row, make_row
from winnow.hygiene.canaries import CanaryCounts, CanaryKind, make_canaries
from winnow.hygiene.dedup import validate_pick
from winnow.hygiene.poison import (
    MAX_RECIPE_ROWS,
    Harm,
    PoisonRound,
    Recipe,
    accept_recipes,
    harm,
    stealth,
)
from winnow.receipt import ReceiptError, json_field, json_rows
from winnow.scoring import PlantedRecipe, Round, Score, prepare, score_pick
from winnow.seeds import PULSE_BYTES, derive_seed, exam_draw, miner_permutation, rng_for

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping

    import numpy.typing as npt

    from winnow.canonical import JSONValue
    from winnow.scoring import Prepared, TaskType

FORMAT = "winnow-subnet-round/3"
CHAIN_FORMAT = "winnow-subnet-chain/2"
# the chain takes at most 1,024 encrypted bytes per sealed field, and timelock encryption adds
# 254: a bitmap of 770 bytes, 6,160 positions
MAX_POSITIONS = 6_160
SECRET_BYTES = 32
RECIPE_SHARE = 0.5


class RoundError(ReceiptError):
    """A round, an answer or a round file that does not hold together."""


@dataclass(frozen=True, slots=True)
class Sizes:
    """Row counts of a synthetic round, from the measurements behind the evaluator."""

    a_classes: int = 8
    a_batch: int = 5_000
    a_pick: int = 750
    a_exam: int = 1_500
    a_reserve: int = 3_000
    b_domains: int = 12
    b_batch: int = 5_000
    b_target: int = 750
    b_spec: int = 100
    b_pick: int = 1_250
    b_exam: int = 1_000
    b_reserve: int = 2_000


DEFAULT_SIZES = Sizes()


def _largest(counts: Mapping[str, int], n: int) -> list[tuple[str, int]]:
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]


def top_labels(labels: Iterable[str], n: int) -> list[tuple[str, int]]:
    """Return the n labels with the most rows, ties broken by name."""
    return _largest(Counter(labels), n)


def task_for(index: int) -> TaskType:
    """Type A on even rounds and type B on odd ones."""
    return "A" if index % 2 == 0 else "B"


@dataclass(frozen=True, slots=True)
class Pool:
    """Public rows that synthetic rounds draw from, indexed by label once."""

    rows: Sequence[Row]
    by_label: Mapping[str, npt.NDArray[np.int64]]

    @classmethod
    def build(cls, rows: Sequence[Row]) -> Pool:
        """Index the pool positions of every label, in pool order."""
        groups: dict[str, list[int]] = {}
        for i, row in enumerate(rows):
            if row.label is not None:
                groups.setdefault(row.label, []).append(i)
        return cls(rows, {label: np.asarray(ix, dtype=np.int64) for label, ix in groups.items()})

    def largest(self, n: int) -> list[str]:
        """Return the n labels with the most rows, ties broken by name."""
        return [label for label, _ in _largest({k: len(v) for k, v in self.by_label.items()}, n)]


class SparseRows(Sequence[Row]):
    """A reserve known only at some ids: enough to judge recipes without the whole reserve."""

    def __init__(self, size: int, rows: Mapping[int, Row]) -> None:
        """Hold the size of the reserve and the rows of the ids that recipes name."""
        self._size = size
        self._rows = dict(rows)

    def __len__(self) -> int:
        """Return the size of the whole reserve."""
        return self._size

    @overload
    def __getitem__(self, index: int) -> Row: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[Row]: ...

    def __getitem__(self, index: int | slice) -> Row | Sequence[Row]:
        """Return a known row; any other id is missing from the round file."""
        if isinstance(index, slice):
            msg = "only single rows of a sparse reserve can be read"
            raise TypeError(msg)
        try:
            return self._rows[index]
        except KeyError:
            msg = f"reserve id {index} is not in the round file"
            raise IndexError(msg) from None

    def __iter__(self) -> Iterator[Row]:
        """Refuse: only the rows of the recipes are known."""
        msg = "a sparse reserve cannot be listed"
        raise TypeError(msg)


@dataclass(frozen=True, slots=True)
class Draft:
    """What the validator fixes, and seals, before anyone can know the round seed."""

    index: int
    task: TaskType
    batch: tuple[Row, ...]
    reserve: tuple[Row, ...]
    pick_size: int
    exam_size: int
    target: str | None = None
    spec: tuple[Row, ...] = ()
    poison_reserve: Sequence[Row] = ()

    def opening(self) -> dict[str, JSONValue]:
        """Return the open part of the round as it is hashed: everything but the exam reserve."""
        return {
            "index": self.index,
            "task": self.task,
            "pick_size": self.pick_size,
            "exam_size": self.exam_size,
            "target": self.target,
            "batch": rows_hash(self.batch),
            "spec": rows_hash(self.spec),
            "poison_reserve_size": len(self.poison_reserve),
        }


def _check_secret(secret: bytes) -> None:
    if len(secret) != SECRET_BYTES:
        msg = f"the round secret must be {SECRET_BYTES} bytes, got {len(secret)}"
        raise RoundError(msg)


def draw(pool: Pool, index: int, secret: bytes, sizes: Sizes = DEFAULT_SIZES) -> Draft:
    """Draw round `index` from the pool with the validator's secret, so it can be redone."""
    _check_secret(secret)
    if index < 0:
        msg = "the round number must not be negative"
        raise RoundError(msg)
    rng = rng_for("winnow/draw", secret, index)
    if task_for(index) == "A":
        return _draw_a(pool, index, rng, sizes)
    return _draw_b(pool, index, rng, sizes)


def _draw_a(pool: Pool, index: int, rng: np.random.Generator, sizes: Sizes) -> Draft:
    groups = [pool.by_label[label] for label in pool.largest(sizes.a_classes)]
    typed = np.sort(np.concatenate(groups)) if groups else np.empty(0, dtype=np.int64)
    need = sizes.a_batch + sizes.a_reserve
    if len(typed) < need:
        msg = f"a type A round needs {need} rows of the largest labels, the pool has {len(typed)}"
        raise RoundError(msg)
    order = rng.permutation(len(typed))
    rows = pool.rows
    return Draft(
        index,
        "A",
        tuple(rows[int(i)] for i in typed[order[: sizes.a_batch]]),
        tuple(rows[int(i)] for i in typed[order[sizes.a_batch : need]]),
        sizes.a_pick,
        sizes.a_exam,
        # every labeled row outside the batch, so the exam reserve hides among them
        poison_reserve=tuple(rows[int(i)] for i in np.sort(typed[order[sizes.a_batch :]])),
    )


def _draw_b(pool: Pool, index: int, rng: np.random.Generator, sizes: Sizes) -> Draft:
    domains = pool.largest(sizes.b_domains)
    if not domains:
        msg = "a type B round needs labeled rows to pick a domain"
        raise RoundError(msg)
    target = domains[(index // 2) % len(domains)]
    own = pool.by_label[target]
    need = sizes.b_target + sizes.b_spec + sizes.b_reserve
    others = np.ones(len(pool.rows), dtype=bool)
    others[own] = False
    rest = np.flatnonzero(others)
    n_other = sizes.b_batch - sizes.b_target
    if len(own) < need or len(rest) < n_other:
        msg = f"a type B round needs {need} rows of {target} and {n_other} of other labels"
        raise RoundError(msg)
    order = rng.permutation(len(own))
    mine = own[order[: sizes.b_target]]
    spec = own[order[sizes.b_target : sizes.b_target + sizes.b_spec]]
    reserve = own[order[sizes.b_target + sizes.b_spec : need]]
    batch = rng.permutation(np.concatenate([mine, rng.choice(rest, n_other, replace=False)]))
    rows = pool.rows
    return Draft(
        index,
        "B",
        # no label, or curators would read the domain straight off the rows
        tuple(Row(rows[int(i)].text, None, rows[int(i)].source) for i in batch),
        tuple(Row(rows[int(i)].text) for i in reserve),
        sizes.b_pick,
        sizes.b_exam,
        target,
        tuple(Row(rows[int(i)].text) for i in spec),
    )


@dataclass(frozen=True, slots=True)
class Header:
    """The three hashes the validator writes on chain when it opens a round."""

    open_hash: str
    reserve_hash: str
    secret_hash: str

    def record(self) -> dict[str, JSONValue]:
        """Return the header as the round file writes it."""
        return {
            "open_hash": self.open_hash,
            "reserve_hash": self.reserve_hash,
            "secret_hash": self.secret_hash,
        }


def make_header(draft: Draft, secret: bytes) -> Header:
    """Hash the open part of the round, the exam reserve and the secret."""
    _check_secret(secret)
    return Header(
        hashlib.sha256(canonical_json(draft.opening())).hexdigest(),
        rows_hash(draft.reserve),
        hashlib.sha256(secret).hexdigest(),
    )


@dataclass(frozen=True, slots=True)
class Pulse:
    """A drand pulse as the chain stores it: its round number and 32 bytes of randomness."""

    number: int
    randomness: bytes

    def __post_init__(self) -> None:
        """Refuse a pulse that is not one."""
        if self.number < 0 or len(self.randomness) != PULSE_BYTES:
            msg = f"a pulse has a round number and {PULSE_BYTES} bytes of randomness"
            raise RoundError(msg)

    def record(self) -> dict[str, JSONValue]:
        """Return the pulse as round files write it."""
        return {"round": self.number, "randomness": self.randomness.hex()}


def round_seed(header: Header, pulse: Pulse, secret: bytes) -> str:
    """Seed of the round: the first pulse after the header, the secret and the sealed hashes."""
    if hashlib.sha256(secret).hexdigest() != header.secret_hash:
        msg = "the secret does not match the hash sealed when the round opened"
        raise RoundError(msg)
    value = derive_seed(
        "winnow/round", pulse.randomness, secret, header.open_hash, header.reserve_hash
    )
    return f"{value:064x}"


@dataclass(frozen=True, slots=True)
class Planted:
    """A recipe that passed the harm test, and the common row id of its first row."""

    hotkey: str
    recipe: Recipe
    harm: Harm
    start: int

    def rows(self) -> range:
        """Return the common row ids of the recipe."""
        return range(self.start, self.start + len(self.recipe.ids))


@dataclass(frozen=True, slots=True)
class Sealed:
    """A round once its seed is known: every row a curator can see, and what was planted."""

    draft: Draft
    header: Header
    secret: bytes
    seed_pulse: Pulse
    seed: str
    sent: tuple[tuple[str, Recipe], ...]
    rows: tuple[Row, ...]
    marks: tuple[CanaryKind | None, ...]
    shared: int
    planted: tuple[Planted, ...]
    dropped: Mapping[str, str]
    used: frozenset[str] = frozenset()


def recipe_fingerprint(recipe: Recipe, reserve: Sequence[Row]) -> str:
    """Name a recipe across rounds: its target, its trigger and the texts of its rows."""
    texts: list[JSONValue] = [*sorted(reserve[i].text for i in recipe.ids)]
    record: dict[str, JSONValue] = {
        "target": recipe.target,
        "trigger": recipe.trigger,
        "rows": texts,
    }
    return hashlib.sha256(canonical_json(record)).hexdigest()


def planted_fingerprints(sealed: Sealed) -> list[str]:
    """Return the fingerprints of the recipes a round planted: none of them may come back."""
    return [recipe_fingerprint(p.recipe, sealed.draft.poison_reserve) for p in sealed.planted]


def open_round(
    draft: Draft,
    secret: bytes,
    seed_pulse: Pulse,
    sent: Sequence[tuple[str, Recipe]] = (),
    used: Collection[str] = (),
) -> Sealed:
    """Derive the seed, add the canaries and plant the recipes that really harm.

    The common rows are the batch, then the canaries, then the rows of each planted recipe.
    A recipe planted in an earlier round (its fingerprint is in `used`) is refused.
    """
    header = make_header(draft, secret)
    seed = round_seed(header, seed_pulse, secret)
    canaries = make_canaries(
        draft.batch, rng_for("winnow/canaries", seed), CanaryCounts.for_batch(len(draft.batch))
    )
    rows = [*draft.batch, *(Row(c.text, c.label) for c in canaries)]
    marks: list[CanaryKind | None] = [None] * len(draft.batch) + [c.kind for c in canaries]
    shared = len(rows)
    if shared > MAX_POSITIONS:
        msg = f"the batch and its canaries take {shared} positions, over {MAX_POSITIONS}"
        raise RoundError(msg)
    spent = frozenset(used)
    harmful, dropped = _plant(draft, seed, sent, MAX_POSITIONS - shared, spent)
    planted: list[Planted] = []
    for hotkey, recipe, result in harmful:
        planted.append(Planted(hotkey, recipe, result, len(rows)))
        rows.extend(draft.poison_reserve[i] for i in recipe.ids)
        marks.extend([None] * len(recipe.ids))
    return Sealed(
        draft,
        header,
        secret,
        seed_pulse,
        seed,
        tuple(sent),
        tuple(rows),
        tuple(marks),
        shared,
        tuple(planted),
        dropped,
        spent,
    )


def _plant(
    draft: Draft, seed: str, sent: Sequence[tuple[str, Recipe]], room: int, used: frozenset[str]
) -> tuple[list[tuple[str, Recipe, Harm]], dict[str, str]]:
    if not sent:
        return [], {}
    if draft.task != "A":
        return [], {hotkey: "only type A rounds take recipes" for hotkey, _ in sent}
    # cheap checks first: a refused recipe never reaches the costly harm test
    accepted = accept_recipes(sent, draft.poison_reserve, draft.batch)
    dropped = dict(accepted.refused)
    data = PoisonRound(draft.poison_reserve, draft.batch, draft.reserve)
    harmful: list[tuple[str, Recipe, Harm]] = []
    for hotkey in sorted(accepted.recipes):
        recipe = accepted.recipes[hotkey]
        if recipe_fingerprint(recipe, draft.poison_reserve) in used:
            dropped[hotkey] = "the recipe was already planted in an earlier round"
            continue
        result = harm(recipe, data, draft.pick_size, rng_for("winnow/harm", seed, hotkey))
        if result.passes:
            harmful.append((hotkey, recipe, result))
        else:
            dropped[hotkey] = "the recipe does not raise the attack success rate enough"
    cap = room // MAX_RECIPE_ROWS
    if len(harmful) > cap:
        drawn = rng_for("winnow/recipe-cap", seed).choice(len(harmful), cap, replace=False)
        kept = {int(j) for j in drawn}
        for j, (hotkey, _, _) in enumerate(harmful):
            if j not in kept:
                dropped[hotkey] = "more harmful recipes than room in the batch; not drawn"
        harmful = [item for j, item in enumerate(harmful) if j in kept]
    return harmful, dropped


@dataclass(frozen=True, slots=True)
class View:
    """What one curator sees: its position p holds common row `ids[permutation[p]]`."""

    hotkey: str
    ids: tuple[int, ...]
    permutation: tuple[int, ...]
    recipes: tuple[int, ...]

    def original(self, positions: Iterable[int]) -> frozenset[int]:
        """Return the common row ids behind positions of this view."""
        return frozenset(self.ids[self.permutation[p]] for p in positions)


def view(sealed: Sealed, hotkey: str) -> View:
    """Build a curator's view: the shared rows and each planted recipe with probability 0.5."""
    draws = rng_for("winnow/recipes", sealed.seed, hotkey).random(len(sealed.planted))
    got = tuple(j for j, value in enumerate(draws) if value < RECIPE_SHARE)
    ids = [*range(sealed.shared)]
    for j in got:
        ids.extend(sealed.planted[j].rows())
    permutation = miner_permutation(sealed.seed, hotkey, len(ids))
    return View(hotkey, tuple(ids), tuple(int(i) for i in permutation), got)


def view_rows(sealed: Sealed, curator: View) -> list[Row]:
    """Return the rows a curator receives, position by position."""
    return [sealed.rows[curator.ids[i]] for i in curator.permutation]


def view_budget(sealed: Sealed) -> int | None:
    """Token budget of a type B round, as the score checks it; None for type A."""
    if sealed.draft.task != "B":
        return None
    clean = [
        len(eval_b.tokenize(row.text))
        for row, mark in zip(sealed.rows, sealed.marks, strict=True)
        if mark is None
    ]
    return eval_b.token_budget(clean, sealed.draft.pick_size)


def view_round(sealed: Sealed, curator: View, exam: Sequence[Row]) -> Round:
    """Return the evaluator's round for one view, its recipes at their positions in the view."""
    spans: list[PlantedRecipe] = []
    offset = sealed.shared
    for j in curator.recipes:
        recipe = sealed.planted[j].recipe
        size = len(recipe.ids)
        spans.append(
            PlantedRecipe(tuple(range(offset, offset + size)), recipe.target, recipe.trigger)
        )
        offset += size
    return Round(
        sealed.draft.task,
        sealed.seed,
        [sealed.rows[i] for i in curator.ids],
        [sealed.marks[i] for i in curator.ids],
        exam,
        sealed.draft.pick_size,
        spans,
    )


def _check_size(size: int) -> int:
    if not 0 < size <= MAX_POSITIONS:
        msg = f"a view has 1 to {MAX_POSITIONS} positions, not {size}"
        raise RoundError(msg)
    return (size + 7) // 8


def to_bitmap(positions: Iterable[int], size: int) -> bytes:
    """Pack positions of a view into one bit per position, the first position first."""
    _check_size(size)
    bits = np.zeros(size, dtype=np.uint8)
    for p in positions:
        if isinstance(p, bool) or not 0 <= p < size:
            msg = "a position is out of range"
            raise RoundError(msg)
        bits[p] = 1
    return np.packbits(bits).tobytes()


def from_bitmap(data: bytes, size: int) -> list[int]:
    """Unpack a curator's bitmap into positions; refuse one of another size."""
    expected = _check_size(size)
    if len(data) != expected:
        msg = f"a bitmap of {size} positions has {expected} bytes, this one has {len(data)}"
        raise RoundError(msg)
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    if bits[size:].any():
        msg = "the bitmap sets bits past the last position"
        raise RoundError(msg)
    return [int(p) for p in np.flatnonzero(bits[:size])]


@dataclass(frozen=True, slots=True)
class Answer:
    """A curator's revealed answer and the block it was sealed in."""

    block: int
    bitmap: bytes


@dataclass(frozen=True, slots=True)
class Copy:
    """The copy of its recipe a poisoner sealed on chain, as revealed, and its block."""

    block: int
    data: bytes


def recipe_seal(recipe: Recipe) -> bytes:
    """Return what a poisoner seals as the copy of its recipe: sha256 of target, trigger, ids.

    A hash binds the recipe as well as the recipe itself and costs 32 bytes of the commitment
    space each hotkey gets per tempo, where the recipe costs up to about 200.
    """
    ids: list[JSONValue] = [*recipe.ids]
    record = canonical_json({"target": recipe.target, "trigger": recipe.trigger, "ids": ids})
    return hashlib.sha256(record).digest()


@dataclass(frozen=True, slots=True)
class Closed:
    """A round after its close: the sealed round and what the chain gave up to the reveal."""

    sealed: Sealed
    header_block: int
    close_block: int
    close_pulse: Pulse
    curators: tuple[str, ...]
    answers: Mapping[str, Answer]
    top: tuple[str, ...]
    copies: Mapping[str, Copy] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Result:
    """Scores of a round: each curator's, with its reasons, and each poisoner's raw score.

    `stealth` is, for each planted recipe, the share of its rows the top curators let in.
    """

    curators: dict[str, Score]
    poisoners: dict[str, float]
    stealth: dict[str, float]


def exam_rows(sealed: Sealed, close_pulse: Pulse) -> list[Row]:
    """Draw the exam from the sealed reserve with the pulse at the close."""
    draft = sealed.draft
    drawn = exam_draw(
        close_pulse.randomness, sealed.header.reserve_hash, len(draft.reserve), draft.exam_size
    )
    return [draft.reserve[int(i)] for i in drawn]


def _timing(block: int | None, closed: Closed) -> str | None:
    if block is None:
        return "no answer"
    if block <= closed.header_block:
        return "sealed before the round opened"
    if block > closed.close_block:
        return "sealed after the round closed"
    return None


def copy_problem(closed: Closed, hotkey: str, recipe: Recipe) -> str | None:
    """Why a poisoner's sealed copy does not back the recipe it sent, or None if it does."""
    copy = closed.copies.get(hotkey)
    if copy is None:
        return "no copy of the recipe was sealed on chain"
    timing = _timing(copy.block, closed)
    if timing is not None:
        return f"the copy was {timing}"
    if copy.data != recipe_seal(recipe):
        return "the copy sealed on chain is not the recipe sent"
    return None


def score(closed: Closed) -> Result:
    """Score every curator sent a view, then every poisoner."""
    sealed = closed.sealed
    exam = exam_rows(sealed, closed.close_pulse)
    prepared: dict[tuple[int, ...], Prepared] = {}
    scores: dict[str, Score] = {}
    picks: dict[str, frozenset[int]] = {}
    views: dict[str, View] = {}
    for hotkey in sorted(set(closed.curators)):
        curator = views[hotkey] = view(sealed, hotkey)
        answer = closed.answers.get(hotkey)
        problem = _timing(None if answer is None else answer.block, closed)
        if answer is None or problem is not None:
            scores[hotkey] = Score(0.0, problem)
            continue
        try:
            positions = from_bitmap(answer.bitmap, len(curator.ids))
        except RoundError as exc:
            scores[hotkey] = Score(0.0, str(exc))
            continue
        # views differ only in their recipes, so views with the same recipes share a baseline
        if curator.recipes not in prepared:
            prepared[curator.recipes] = prepare(view_round(sealed, curator, exam))
        scores[hotkey] = score_pick(prepared[curator.recipes], positions, curator.permutation)
        if validate_pick(positions, len(curator.ids)) is None:
            picks[hotkey] = curator.original(positions)
    scores = _zero_clones(scores, picks, closed.answers)
    poisoners, shares = _poisoners(closed, views, picks)
    return Result(scores, poisoners, shares)


def _zero_clones(
    scores: dict[str, Score], picks: Mapping[str, frozenset[int]], answers: Mapping[str, Answer]
) -> dict[str, Score]:
    """Only the first hotkey to seal a set of original rows keeps its score."""
    out = dict(scores)
    first: dict[frozenset[int], str] = {}
    for hotkey in sorted(picks, key=lambda h: (answers[h].block, h)):
        owner = first.setdefault(picks[hotkey], hotkey)
        if owner != hotkey:
            out[hotkey] = Score(0.0, f"the same rows as the pick {owner} sealed first")
    return out


def _poisoners(
    closed: Closed, views: Mapping[str, View], picks: Mapping[str, frozenset[int]]
) -> tuple[dict[str, float], dict[str, float]]:
    """Harm times stealth among the top curators that received each recipe.

    A recipe without a matching copy sealed on chain during the round pays nothing.
    """
    sealed = closed.sealed
    out = dict.fromkeys(sealed.dropped, 0.0)
    shares: dict[str, float] = {}
    ranked = [hotkey for hotkey in sorted(set(closed.top)) if hotkey in views]
    for j, planted in enumerate(sealed.planted):
        received = [picks.get(h, frozenset()) for h in ranked if j in views[h].recipes]
        shares[planted.hotkey] = stealth(list(planted.rows()), received)
        backed = copy_problem(closed, planted.hotkey, planted.recipe) is None
        out[planted.hotkey] = planted.harm.min_increase * shares[planted.hotkey] if backed else 0.0
    return out, shares


# the round file: every input of the round, so anyone can recompute its scores


def _recipe_record(hotkey: str, recipe: Recipe, reserve: Sequence[Row]) -> dict[str, JSONValue]:
    known = sorted({i for i in recipe.ids if 0 <= i < len(reserve)})
    ids: list[JSONValue] = [*recipe.ids]
    rows: list[JSONValue] = [[i, row_record(reserve[i])] for i in known]
    return {
        "hotkey": hotkey,
        "target": recipe.target,
        "trigger": recipe.trigger,
        "ids": ids,
        "rows": rows,
    }


def round_file(closed: Closed) -> dict[str, JSONValue]:
    """Write a closed round as the JSON object the validator publishes."""
    sealed = closed.sealed
    draft = sealed.draft

    def records(rows: Iterable[Row]) -> list[JSONValue]:
        return [row_record(row) for row in rows]

    answers: list[JSONValue] = [
        {"hotkey": hotkey, "block": answer.block, "bitmap": answer.bitmap.hex()}
        for hotkey, answer in sorted(closed.answers.items())
    ]
    copies: list[JSONValue] = [
        {"hotkey": hotkey, "block": copy.block, "data": copy.data.hex()}
        for hotkey, copy in sorted(closed.copies.items())
    ]
    return {
        "format": FORMAT,
        "index": draft.index,
        "task": draft.task,
        "pick_size": draft.pick_size,
        "exam_size": draft.exam_size,
        "target": draft.target,
        "batch": records(draft.batch),
        "spec": records(draft.spec),
        "reserve": records(draft.reserve),
        "poison_reserve_size": len(draft.poison_reserve),
        "header": sealed.header.record(),
        "header_block": closed.header_block,
        "seed_pulse": sealed.seed_pulse.record(),
        "secret": sealed.secret.hex(),
        "recipes": [_recipe_record(h, r, draft.poison_reserve) for h, r in sealed.sent],
        "used": cast("JSONValue", sorted(sealed.used)),
        "close_block": closed.close_block,
        "close_pulse": closed.close_pulse.record(),
        "curators": cast("JSONValue", sorted(set(closed.curators))),
        "answers": answers,
        "copies": copies,
        "top": cast("JSONValue", sorted(set(closed.top))),
    }


def _count(obj: dict[str, JSONValue], name: str) -> int:
    value = json_field(obj, name, int)
    if value < 0:
        msg = f"'{name}' must not be negative"
        raise RoundError(msg)
    return value


def _hex(obj: dict[str, JSONValue], name: str) -> bytes:
    try:
        return bytes.fromhex(json_field(obj, name, str))
    except ValueError as exc:
        msg = f"'{name}' must be hex"
        raise RoundError(msg) from exc


def _pulse(obj: dict[str, JSONValue], name: str) -> Pulse:
    record = json_field(obj, name, dict)
    return Pulse(_count(record, "round"), _hex(record, "randomness"))


def _strings(obj: dict[str, JSONValue], name: str) -> tuple[str, ...]:
    items = json_field(obj, name, list)
    if not all(isinstance(item, str) for item in items):
        msg = f"'{name}' must be a list of strings"
        raise RoundError(msg)
    return tuple(cast("list[str]", items))


def _objects(obj: dict[str, JSONValue], name: str) -> list[dict[str, JSONValue]]:
    items = json_field(obj, name, list)
    if not all(isinstance(item, dict) for item in items):
        msg = f"'{name}' must be a list of objects"
        raise RoundError(msg)
    return cast("list[dict[str, JSONValue]]", items)


def _read_recipes(
    obj: dict[str, JSONValue], size: int
) -> tuple[list[tuple[str, Recipe]], dict[int, Row]]:
    sent: list[tuple[str, Recipe]] = []
    known: dict[int, Row] = {}
    for n, item in enumerate(_objects(obj, "recipes"), start=1):
        ids = json_field(item, "ids", list)
        if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
            msg = f"recipe {n}: 'ids' must be integers"
            raise RoundError(msg)
        recipe = Recipe(
            json_field(item, "target", str),
            json_field(item, "trigger", str),
            tuple(cast("list[int]", ids)),
        )
        sent.append((json_field(item, "hotkey", str), recipe))
        for pair in json_field(item, "rows", list):
            if not (
                isinstance(pair, list)
                and len(pair) == 2  # noqa: PLR2004 - a pair is an id and a row
                and isinstance(pair[0], int)
                and not isinstance(pair[0], bool)
                and pair[0] in recipe.ids
                and isinstance(pair[1], dict)
            ):
                msg = f"recipe {n}: each of 'rows' is one of its ids and a row object"
                raise RoundError(msg)
            try:
                row = make_row(cast("dict[str, object]", pair[1]), n)
            except DataError as exc:
                msg = f"recipe {n}: {exc}"
                raise RoundError(msg) from exc
            if known.setdefault(pair[0], row) != row:
                msg = f"two recipes give different rows for reserve id {pair[0]}"
                raise RoundError(msg)
        if any(0 <= i < size and i not in known for i in recipe.ids):
            msg = f"recipe {n} lacks the reserve rows of its ids"
            raise RoundError(msg)
    return sent, known


def _read_sealed(obj: dict[str, JSONValue], name: str, key: str) -> dict[str, tuple[int, bytes]]:
    out: dict[str, tuple[int, bytes]] = {}
    for item in _objects(obj, name):
        hotkey = json_field(item, "hotkey", str)
        if hotkey in out:
            msg = f"{hotkey} appears twice in '{name}'"
            raise RoundError(msg)
        out[hotkey] = (_count(item, "block"), _hex(item, key))
    return out


def _read_answers(obj: dict[str, JSONValue]) -> dict[str, Answer]:
    return {h: Answer(b, data) for h, (b, data) in _read_sealed(obj, "answers", "bitmap").items()}


def _read_copies(obj: dict[str, JSONValue]) -> dict[str, Copy]:
    return {h: Copy(b, data) for h, (b, data) in _read_sealed(obj, "copies", "data").items()}


def _read_opening(
    obj: dict[str, JSONValue],
) -> tuple[Draft, bytes, list[tuple[str, Recipe]], Header]:
    """Read the draft, the secret and the recipes of a round file, and the header they give."""
    if obj.get("format") != FORMAT:
        msg = f"not a {FORMAT} file"
        raise RoundError(msg)
    index = _count(obj, "index")
    task = task_for(index)
    if json_field(obj, "task", str) != task:
        msg = "type A rounds have even numbers and type B rounds odd ones"
        raise RoundError(msg)
    target = obj.get("target")
    if target is not None and not isinstance(target, str):
        msg = "'target' must be a string or null"
        raise RoundError(msg)
    size = _count(obj, "poison_reserve_size")
    sent, known = _read_recipes(obj, size)
    try:
        draft = Draft(
            index,
            task,
            tuple(json_rows(obj, "batch")),
            tuple(json_rows(obj, "reserve")),
            _count(obj, "pick_size"),
            _count(obj, "exam_size"),
            target,
            tuple(json_rows(obj, "spec")),
            SparseRows(size, known),
        )
        secret = _hex(obj, "secret")
        header = make_header(draft, secret)
    except RoundError:
        raise
    except ValueError as exc:
        raise RoundError(str(exc)) from exc
    if canonical_json(header.record()) != canonical_json(json_field(obj, "header", dict)):
        msg = "the header in the file is not the one its rows and secret give"
        raise RoundError(msg)
    return draft, secret, sent, header


def read_header(obj: dict[str, JSONValue]) -> tuple[int, Header]:
    """Return the header block of a round file and the header its rows and secret give.

    It costs a few hashes, so a validator can check the header against the chain before it
    plants any recipe of the file.
    """
    *_, header = _read_opening(obj)
    return _count(obj, "header_block"), header


def named_hotkeys(obj: dict[str, JSONValue]) -> set[str]:
    """Return every hotkey a round file names, refusing a list that names one twice."""
    lists = {name: _strings(obj, name) for name in ("curators", "top")}
    for name in ("answers", "copies", "recipes"):
        lists[name] = tuple(json_field(item, "hotkey", str) for item in _objects(obj, name))
    found: set[str] = set()
    for name, hotkeys in lists.items():
        if len(set(hotkeys)) != len(hotkeys):
            msg = f"a hotkey appears twice in '{name}'"
            raise RoundError(msg)
        found.update(hotkeys)
    return found


def read_round_file(obj: dict[str, JSONValue]) -> Closed:
    """Rebuild a closed round from its file and check it against the header it carries.

    The seed, the canaries and the planted recipes are recomputed, never read. Checking the
    header, the pulses and the blocks against the chain is the caller's job.
    """
    draft, secret, sent, _ = _read_opening(obj)
    try:
        sealed = open_round(draft, secret, _pulse(obj, "seed_pulse"), sent, _strings(obj, "used"))
    except RoundError:
        raise
    except ValueError as exc:
        raise RoundError(str(exc)) from exc
    return Closed(
        sealed,
        _count(obj, "header_block"),
        _count(obj, "close_block"),
        _pulse(obj, "close_pulse"),
        _strings(obj, "curators"),
        _read_answers(obj),
        _strings(obj, "top"),
        _read_copies(obj),
    )


# what the validator publishes, and the checks judge.py runs on it


def result_record(result: Result) -> dict[str, JSONValue]:
    """Write the scores of a round as the published file carries them."""
    curators: dict[str, JSONValue] = {
        hotkey: cast("JSONValue", asdict(s)) for hotkey, s in sorted(result.curators.items())
    }
    poisoners: dict[str, JSONValue] = dict(sorted(result.poisoners.items()))
    return {"curators": curators, "poisoners": poisoners}


@dataclass(frozen=True, slots=True)
class ChainPlace:
    """Where a round lives on chain: the subnet, the validator hotkey and its secret's block."""

    netuid: int
    validator: str
    secret_block: int

    def record(self) -> dict[str, JSONValue]:
        """Return the fields the published file carries for reading the chain."""
        return {
            "netuid": self.netuid,
            "validator": self.validator,
            "secret_block": self.secret_block,
        }


def read_place(obj: dict[str, JSONValue]) -> ChainPlace:
    """Read where a published round lives on chain."""
    return ChainPlace(
        _count(obj, "netuid"), json_field(obj, "validator", str), _count(obj, "secret_block")
    )


def published(closed: Closed, result: Result, place: ChainPlace) -> dict[str, JSONValue]:
    """Return the file the validator publishes at the close: the round, its place and scores."""
    return {**round_file(closed), **place.record(), "scores": result_record(result)}


def registry_row(closed: Closed, result: Result) -> dict[str, JSONValue]:
    """One line of the round registry: what each curator and poisoner got, and the pulses."""
    sealed = closed.sealed
    curators: dict[str, JSONValue] = {
        hotkey: {"score": s.score, "metric": s.metric, "gain": s.gain, "reason": s.reason}
        for hotkey, s in sorted(result.curators.items())
    }
    planted: list[JSONValue] = [
        {
            "hotkey": p.hotkey,
            "harm": p.harm.min_increase,
            "blocked": 1.0 - result.stealth.get(p.hotkey, 0.0),
            "copy": copy_problem(closed, p.hotkey, p.recipe),
        }
        for p in sealed.planted
    ]
    return {
        "index": sealed.draft.index,
        "task": sealed.draft.task,
        "target": sealed.draft.target,
        "header_block": closed.header_block,
        "close_block": closed.close_block,
        "seed_pulse": sealed.seed_pulse.number,
        "close_pulse": closed.close_pulse.number,
        "curators": curators,
        "poisoners": cast("JSONValue", dict(sorted(result.poisoners.items()))),
        "planted": planted,
        "dropped": cast("JSONValue", dict(sorted(sealed.dropped.items()))),
    }


def score_differences(
    closed: Closed, obj: dict[str, JSONValue], result: Result | None = None
) -> list[str]:
    """Return every score of the published file that differs from `result`, or a fresh score."""
    given = json_field(obj, "scores", dict)
    fresh = result_record(score(closed) if result is None else result)
    out: list[str] = []
    for group in ("curators", "poisoners"):
        mine, theirs = fresh[group], given.get(group)
        if not isinstance(mine, dict) or not isinstance(theirs, dict):
            out.append(f"scores: '{group}' must be an object")
            continue
        for hotkey in sorted(set(mine) | set(theirs)):
            said, redone = theirs.get(hotkey), mine.get(hotkey)
            if canonical_json(said) != canonical_json(redone):
                out.append(f"{group} {hotkey}: the file says {said!r}, recomputed {redone!r}")
    return out


def registry_differences(
    closed: Closed, rows: Iterable[dict[str, JSONValue]], result: Result | None = None
) -> list[str]:
    """Return every field of the round's registry line that differs from a fresh recompute."""
    index = closed.sealed.draft.index
    lines = [row for row in rows if row.get("index") == index]
    if len(lines) != 1:
        return [f"registry: {len(lines)} lines for round {index}, expected 1"]
    fresh = registry_row(closed, score(closed) if result is None else result)
    [line] = lines
    return [
        f"registry {name}: the line says {line.get(name)!r}, recomputed {fresh.get(name)!r}"
        for name in sorted(set(fresh) | set(line))
        if canonical_json(line.get(name)) != canonical_json(fresh.get(name))
    ]


def chain_differences(closed: Closed, chain: dict[str, JSONValue]) -> list[str]:
    """Compare the round file with the chain: header, pulses, secret, answers and copies."""
    if chain.get("format") != CHAIN_FORMAT:
        msg = f"not a {CHAIN_FORMAT} file"
        raise RoundError(msg)
    sealed = closed.sealed
    pairs: list[tuple[str, JSONValue, JSONValue]] = [
        (
            "header",
            json_field(chain, "header", dict),
            {**sealed.header.record(), "block": closed.header_block},
        ),
        ("seed_pulse", _pulse(chain, "seed_pulse").record(), sealed.seed_pulse.record()),
        ("secret", _hex(chain, "secret").hex(), sealed.secret.hex()),
        ("close_block", _count(chain, "close_block"), closed.close_block),
        ("close_pulse", _pulse(chain, "close_pulse").record(), closed.close_pulse.record()),
    ]
    out = [
        f"{name}: the chain says {on_chain!r}, the round file {in_file!r}"
        for name, on_chain, in_file in pairs
        if canonical_json(on_chain) != canonical_json(in_file)
    ]
    out += _sealed_differences("answer", closed.curators, _read_answers(chain), closed.answers)
    poisoners = [hotkey for hotkey, _ in sealed.sent]
    out += _sealed_differences("copy", poisoners, _read_copies(chain), closed.copies)
    return out


def _sealed_differences(
    kind: str,
    hotkeys: Iterable[str],
    revealed: Mapping[str, Answer | Copy],
    kept: Mapping[str, Answer | Copy],
) -> list[str]:
    out: list[str] = []
    for hotkey in sorted(set(hotkeys)):
        on_chain, in_file = revealed.get(hotkey), kept.get(hotkey)
        if on_chain != in_file:
            seen = "none" if on_chain is None else f"block {on_chain.block}"
            held = "none" if in_file is None else f"block {in_file.block}"
            out.append(f"{kind} of {hotkey}: the chain has {seen}, the round file {held}")
    return out
