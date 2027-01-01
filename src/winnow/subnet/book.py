"""What a validator remembers between rounds: the EMA of each mechanism, used recipes, strikes.

Scores are smoothed per hotkey with the starter's ScoreBook, one per mechanism (curators on
mechid 0, poisoners on mechid 1). A recipe is planted once. A hotkey whose second recipe is
refused as malformed, reused or outside its share, or planted without its copy on chain, or
whose second pick is a clone, gets no more tasks of that kind and no more weight.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from winnow.rounds import NO_HARM, NOT_DRAWN, NOT_TYPE_A, copy_problem, planted_fingerprints
from winnow.subnet.core.scoring import ScoreBook

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from winnow.canonical import JSONValue
    from winnow.rounds import Closed, Result

FORMAT = "winnow-validator-state/1"
STRIKES_TO_EXCLUDE = 2
CURATORS, POISONERS = 0, 1
MECHANISMS = (CURATORS, POISONERS)
# refusals that do not mark a poisoner as sending bad recipes: the seed left it out, the round
# took none, or a well-formed recipe fell short of the harm test, whose draws are noisy near
# the threshold; such a recipe still earns 0 and releases no collateral
_NOT_A_STRIKE = frozenset({NOT_DRAWN, NOT_TYPE_A, NO_HARM})
_CLONE = "the same rows as the pick "


class StateError(ValueError):
    """A saved validator state that cannot be read back."""


def _empty_strikes() -> dict[int, dict[str, int]]:
    return {mech: {} for mech in MECHANISMS}


def _empty_excluded() -> dict[int, set[str]]:
    return {mech: set() for mech in MECHANISMS}


@dataclass
class Book:
    """The state one validator keeps; `next_index` is the number of the next round it opens."""

    alpha: float
    books: dict[int, ScoreBook] = field(init=False)
    used: set[str] = field(default_factory=set)
    strikes: dict[int, dict[str, int]] = field(default_factory=_empty_strikes)
    excluded: dict[int, set[str]] = field(default_factory=_empty_excluded)
    next_index: int = 0

    def __post_init__(self) -> None:
        """Start both mechanisms with no scores."""
        self.books = {mech: ScoreBook(self.alpha) for mech in MECHANISMS}

    def ema(self, mechanism: int, hotkey: str, uid_of: Mapping[str, int]) -> float:
        """Return the smoothed score of a hotkey on a mechanism, 0 if it has none."""
        book = self.books[mechanism]
        uid = uid_of.get(hotkey)
        if uid is None or book.hotkeys.get(uid) != hotkey:
            return 0.0
        return book.scores.get(uid, 0.0)

    def top(self, curators: Iterable[str], uid_of: Mapping[str, int]) -> tuple[str, ...]:
        """Return the curators with an EMA above 0 and at least the median (E6: the top half)."""
        emas = {hotkey: self.ema(CURATORS, hotkey, uid_of) for hotkey in set(curators)}
        if not any(value > 0 for value in emas.values()):
            return ()
        middle = statistics.median(emas.values())
        return tuple(sorted(h for h, value in emas.items() if value > 0 and value >= middle))

    def record(self, closed: Closed, result: Result, uid_of: Mapping[str, int]) -> None:
        """Fold a scored round in: EMAs, the recipes it planted, and strikes."""
        for hotkey, s in result.curators.items():
            if hotkey in uid_of:
                self.books[CURATORS].update(uid_of[hotkey], hotkey, s.score)
            if s.reason is not None and s.reason.startswith(_CLONE):
                self._strike(CURATORS, hotkey)
        for hotkey, value in result.poisoners.items():
            if hotkey in uid_of:
                self.books[POISONERS].update(uid_of[hotkey], hotkey, value)
        sealed = closed.sealed
        for hotkey, reason in sealed.dropped.items():
            if reason not in _NOT_A_STRIKE:
                self._strike(POISONERS, hotkey)
        for planted in sealed.planted:
            if copy_problem(closed, planted.hotkey, planted.recipe) is not None:
                self._strike(POISONERS, planted.hotkey)
        self.used.update(planted_fingerprints(sealed))
        self.next_index = max(self.next_index, sealed.draft.index + 1)

    def _strike(self, mechanism: int, hotkey: str) -> None:
        strikes = self.strikes[mechanism]
        strikes[hotkey] = strikes.get(hotkey, 0) + 1
        if strikes[hotkey] >= STRIKES_TO_EXCLUDE:
            self.excluded[mechanism].add(hotkey)

    def weights(
        self, mechanism: int, live: Mapping[int, str], power: float, burn_uid: int
    ) -> dict[int, float]:
        """Weights for one mechanism over the live metagraph; all to `burn_uid` if none earned."""
        book = self.books[mechanism]
        book.prune(dict(live))
        out = self.excluded[mechanism]
        kept = ScoreBook(self.alpha)
        for uid, value in book.scores.items():
            if book.hotkeys[uid] not in out:
                kept.hotkeys[uid], kept.scores[uid] = book.hotkeys[uid], value
        return kept.weights(power) or {burn_uid: 1.0}

    def record_json(self) -> dict[str, JSONValue]:
        """Return the state as the validator saves it."""

        def scores(book: ScoreBook) -> JSONValue:
            return {str(uid): [book.hotkeys[uid], s] for uid, s in sorted(book.scores.items())}

        return {
            "format": FORMAT,
            "next_index": self.next_index,
            "scores": {str(mech): scores(self.books[mech]) for mech in MECHANISMS},
            "used": cast("JSONValue", sorted(self.used)),
            "strikes": {
                str(mech): cast("JSONValue", dict(sorted(self.strikes[mech].items())))
                for mech in MECHANISMS
            },
            "excluded": {
                str(mech): cast("JSONValue", sorted(self.excluded[mech])) for mech in MECHANISMS
            },
        }

    def save(self, path: Path) -> None:
        """Write the state in one step, so a crash never leaves half a file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.record_json(), indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, alpha: float) -> Book:
        """Read a saved state, or start an empty one if there is none yet."""
        book = cls(alpha)
        if not path.exists():
            return book
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            found = obj["format"]
        except (ValueError, TypeError, KeyError) as exc:
            msg = f"{path} is not a readable {FORMAT} file: {exc}"
            raise StateError(msg) from exc
        if found != FORMAT:
            msg = f"{path} is not a {FORMAT} file"
            raise StateError(msg)
        try:
            for mech in MECHANISMS:
                target = book.books[mech]
                for uid, (hotkey, value) in obj["scores"][str(mech)].items():
                    target.hotkeys[int(uid)] = str(hotkey)
                    target.scores[int(uid)] = float(value)
                book.strikes[mech] = {str(h): int(n) for h, n in obj["strikes"][str(mech)].items()}
                book.excluded[mech] = {str(h) for h in obj["excluded"][str(mech)]}
            book.used = {str(f) for f in obj["used"]}
            book.next_index = int(obj["next_index"])
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            msg = f"{path} is not a readable {FORMAT} file: {exc}"
            raise StateError(msg) from exc
        return book
