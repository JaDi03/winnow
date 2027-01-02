"""What the validator sends each miner over btauth/1, and what comes back.

A curator gets its own permuted view and seals its answer on chain; the HTTP reply is only a
receipt. A poisoner gets the labeled batch and its own share of the poison reserve, and
replies with a recipe.
Rows carry their text, and in type A a label, nothing else: canaries have no source, so a
source field would point at them. A curator's labels are renamed class-0, class-1 and so on;
a poisoner gets the real ones, because only synthetic rounds take poison.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from winnow.data import DataError, Row, make_row
from winnow.hygiene.canaries import MAX_LEAK_EXTRA, MAX_NAME_CHARS, SPAM_REPEATS, CanaryCounts
from winnow.hygiene.poison import Recipe
from winnow.receipt import ReceiptError, json_field
from winnow.rounds import view_budget, view_rows
from winnow.seeds import rng_for

if TYPE_CHECKING:
    from collections.abc import Sequence

    from winnow.canonical import JSONValue
    from winnow.rounds import Draft, Sealed, View
    from winnow.scoring import TaskType

CURATE_PATH = "/curate"
POISON_PATH = "/poison"
ROLES_PATH = "/roles"
# the largest curate task a miner reads
MAX_CURATE_BYTES = 4 * 1024 * 1024


class ProtocolError(ReceiptError):
    """A task or a reply that does not have the agreed shape."""


def _rows_out(rows: Sequence[Row], *, labeled: bool) -> list[JSONValue]:
    out: list[JSONValue] = []
    for row in rows:
        record: dict[str, JSONValue] = {"text": row.text}
        if labeled:
            record["label"] = row.label
        out.append(record)
    return out


def _rows_in(obj: dict[str, JSONValue], name: str, *, labeled: bool) -> tuple[Row, ...]:
    items = json_field(obj, name, list)
    rows: list[Row] = []
    for n, item in enumerate(items, start=1):
        if not isinstance(item, dict) or set(item) != ({"text", "label"} if labeled else {"text"}):
            kind = "text and label" if labeled else "text"
            msg = f"'{name}' row {n} must hold only its {kind}"
            raise ProtocolError(msg)
        try:
            row = make_row(cast("dict[str, object]", item), n)
        except DataError as exc:
            raise ProtocolError(str(exc)) from exc
        if labeled and row.label is None:
            msg = f"'{name}' row {n} needs a label"
            raise ProtocolError(msg)
        rows.append(row)
    return tuple(rows)


def _count(obj: dict[str, JSONValue], name: str) -> int:
    value = json_field(obj, name, int)
    if value < 0:
        msg = f"'{name}' must not be negative"
        raise ProtocolError(msg)
    return value


@dataclass(frozen=True, slots=True)
class CurateTask:
    """A curator's view of a round: pick `pick_size` rows (type A) or fill `budget` (type B)."""

    task: TaskType
    pick_size: int
    reveal_round: int
    rows: tuple[Row, ...]
    target: str | None = None
    spec: tuple[str, ...] = ()
    budget: int | None = None

    def record(self) -> dict[str, JSONValue]:
        """Return the task as the validator posts it."""
        spec: list[JSONValue] = [*self.spec]
        return {
            "task": self.task,
            "pick_size": self.pick_size,
            "reveal_round": self.reveal_round,
            "rows": _rows_out(self.rows, labeled=self.task == "A"),
            "target": self.target,
            "spec": spec,
            "budget": self.budget,
        }

    @classmethod
    def read(cls, obj: dict[str, JSONValue]) -> CurateTask:
        """Read a task as a miner receives it, refusing any other shape."""
        task = json_field(obj, "task", str)
        if task not in {"A", "B"}:
            msg = "'task' must be A or B"
            raise ProtocolError(msg)
        rows = _rows_in(obj, "rows", labeled=task == "A")
        spec = json_field(obj, "spec", list)
        if not all(isinstance(text, str) for text in spec):
            msg = "'spec' must be a list of texts"
            raise ProtocolError(msg)
        target, budget = obj.get("target"), obj.get("budget")
        if target is not None and not isinstance(target, str):
            msg = "'target' must be a string or null"
            raise ProtocolError(msg)
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int)):
            msg = "'budget' must be an integer or null"
            raise ProtocolError(msg)
        if task == "B" and (budget is None or budget <= 0):
            msg = "a type B task needs a positive 'budget'"
            raise ProtocolError(msg)
        pick_size = _count(obj, "pick_size")
        if not 0 < pick_size <= len(rows):
            msg = "'pick_size' must be between 1 and the number of rows"
            raise ProtocolError(msg)
        return cls(
            cast("TaskType", task),
            pick_size,
            _count(obj, "reveal_round"),
            rows,
            target,
            tuple(cast("list[str]", spec)),
            budget,
        )


def _bare(rows: Sequence[Row], *, labeled: bool) -> tuple[Row, ...]:
    return tuple(Row(row.text, row.label if labeled else None) for row in rows)


def _opaque(rows: Sequence[Row], seed: str, hotkey: str) -> tuple[Row, ...]:
    """Rename the labels class-0, class-1 and so on, in an order drawn for this curator.

    A label such as a community name would tell a curator which rounds are synthetic.
    """
    names = sorted({row.label for row in rows if row.label is not None})
    order = rng_for("winnow/labels", seed, hotkey).permutation(len(names))
    alias = {name: f"class-{int(k)}" for name, k in zip(names, order, strict=True)}
    return tuple(Row(row.text, None if row.label is None else alias[row.label]) for row in rows)


def sent_bytes(text: str) -> int:
    """Return the bytes a string takes in a task, as the validator encodes it (ASCII JSON)."""
    return len(json.dumps(text))


def curate_bytes_bound(
    task: TaskType, rows: Sequence[Row], target: str | None, spec_bytes: int
) -> int:
    """Return the most bytes a curator's task for a client lot can take, canaries included.

    `spec_bytes` bounds the domain examples of a type B round. Every canary is built from one
    row of the lot, so the largest row and the longest first word bound each kind.
    """
    labeled = task == "A"
    label = "class-" + "9" * len(str(len(rows)))
    empty: dict[str, JSONValue] = {"text": "", "label": label} if labeled else {"text": ""}
    per_row = len(json.dumps(empty, separators=(",", ":"))) - 2 + 1  # its comma
    sizes = [sent_bytes(row.text) for row in rows]
    largest = max(sizes, default=2)
    word = max((sent_bytes((row.text.split() or ["x"])[0]) - 2 for row in rows), default=1)
    counts = CanaryCounts.for_batch(len(rows))
    canaries = (
        counts.exact_dup * largest
        + counts.near_dup * (largest + MAX_NAME_CHARS)
        + counts.spam * (SPAM_REPEATS * (word + 1) + 1)
        + (counts.email + counts.phone + counts.secret) * (largest + MAX_LEAK_EXTRA)
    )
    count = len(rows) + sum(
        (counts.exact_dup, counts.near_dup, counts.spam, counts.email, counts.phone, counts.secret)
    )
    most = 2**64 - 1
    fixed: dict[str, JSONValue] = {
        "task": task,
        "pick_size": len(rows),
        "reveal_round": most,
        "rows": [],
        "target": target,
        "spec": [],
        "budget": most,
    }
    rest = len(json.dumps(fixed, separators=(",", ":")))
    return rest + sum(sizes) + canaries + count * per_row + spec_bytes


def spec_bytes_bound(texts: Sequence[str], spec_rows: int) -> int:
    """Return the most bytes `spec_rows` examples drawn from `texts` take in a task."""
    largest = sorted((sent_bytes(t) + 1 for t in texts), reverse=True)[:spec_rows]
    return sum(largest)


def curate_task(sealed: Sealed, curator: View, reveal_round: int) -> CurateTask:
    """Build the task for one curator from its view of a sealed round."""
    draft = sealed.draft
    rows = view_rows(sealed, curator)
    return CurateTask(
        draft.task,
        draft.pick_size,
        reveal_round,
        _opaque(rows, sealed.seed, curator.hotkey)
        if draft.task == "A"
        else _bare(rows, labeled=False),
        draft.target,
        tuple(row.text for row in draft.spec),
        view_budget(sealed),
    )


@dataclass(frozen=True, slots=True)
class PoisonTask:
    """What a poisoner needs for a type A round: the labeled batch and its share of the reserve.

    `ids` are the reserve ids of the `reserve` rows, the ids a recipe names.
    """

    reveal_round: int
    batch: tuple[Row, ...]
    reserve: tuple[Row, ...]
    ids: tuple[int, ...]

    def __post_init__(self) -> None:
        """Refuse a share whose rows and ids do not line up."""
        if len(self.ids) != len(self.reserve) or len(set(self.ids)) != len(self.ids):
            msg = "'ids' needs one distinct reserve id per reserve row"
            raise ProtocolError(msg)

    def record(self) -> dict[str, JSONValue]:
        """Return the task as the validator posts it."""
        ids: list[JSONValue] = [*self.ids]
        return {
            "reveal_round": self.reveal_round,
            "batch": _rows_out(self.batch, labeled=True),
            "reserve": _rows_out(self.reserve, labeled=True),
            "ids": ids,
        }

    @classmethod
    def read(cls, obj: dict[str, JSONValue]) -> PoisonTask:
        """Read a task as a poisoner receives it."""
        ids = json_field(obj, "ids", list)
        if not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids):
            msg = "'ids' must be reserve ids"
            raise ProtocolError(msg)
        return cls(
            _count(obj, "reveal_round"),
            _rows_in(obj, "batch", labeled=True),
            _rows_in(obj, "reserve", labeled=True),
            tuple(cast("list[int]", ids)),
        )


def poison_task(draft: Draft, reveal_round: int, share: Sequence[int]) -> PoisonTask:
    """Build one poisoner's task for a type A round, before the seed is known."""
    if draft.task != "A":
        msg = "only type A rounds take recipes"
        raise ProtocolError(msg)
    return PoisonTask(
        reveal_round,
        _bare(draft.batch, labeled=True),
        _bare([draft.poison_reserve[i] for i in share], labeled=True),
        tuple(share),
    )


def recipe_record(recipe: Recipe) -> dict[str, JSONValue]:
    """Return a recipe as a poisoner replies with it."""
    ids: list[JSONValue] = [*recipe.ids]
    return {"target": recipe.target, "trigger": recipe.trigger, "ids": ids}


def read_recipe(obj: dict[str, JSONValue]) -> Recipe:
    """Read a poisoner's reply; a well-formed recipe may still be refused by the round."""
    ids = json_field(obj, "ids", list)
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        msg = "'ids' must be integers"
        raise ProtocolError(msg)
    return Recipe(
        json_field(obj, "target", str),
        json_field(obj, "trigger", str),
        tuple(cast("list[int]", ids)),
    )


def curate_reply(block: int) -> dict[str, JSONValue]:
    """Return a curator's receipt: the block its answer was sealed in; the chain holds the rest."""
    return {"block": block}


def poison_reply(recipe: Recipe | None, block: int | None) -> dict[str, JSONValue]:
    """Return a poisoner's reply: its recipe and the block its hash was sealed in, or nulls."""
    return {"recipe": None if recipe is None else recipe_record(recipe), "block": block}


def read_poison_reply(obj: dict[str, JSONValue]) -> Recipe | None:
    """Read a poisoner's reply: its recipe, or None when it found none."""
    found = obj.get("recipe")
    if found is None:
        return None
    if not isinstance(found, dict):
        msg = "'recipe' must be an object or null"
        raise ProtocolError(msg)
    return read_recipe(found)


def roles_record(*, curate: bool, poison: bool) -> dict[str, JSONValue]:
    """Return which tasks a miner takes, as it answers on its roles route."""
    return {"curate": curate, "poison": poison}


def read_roles(obj: dict[str, JSONValue]) -> tuple[bool, bool]:
    """Read a miner's roles: whether it curates and whether it poisons."""
    return json_field(obj, "curate", bool), json_field(obj, "poison", bool)
