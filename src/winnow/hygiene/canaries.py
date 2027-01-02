"""Synthetic canaries the validator adds to a round, built from the round seed and the batch."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from winnow.data import Row

NEAR_DUP_MIN_WORDS = 20
SPAM_REPEATS = 40
_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"
MAX_NAME_CHARS = 10
_NAME = re.compile(rf"[a-z]{{3,{MAX_NAME_CHARS}}}")
# the most ASCII a leak canary adds to its row: a space, the longest lead, a space, the
# longest value ("Authorization: Bearer " and 40 characters)
MAX_LEAK_EXTRA = 1 + 11 + 1 + 22 + 40


class CanaryKind(StrEnum):
    """What a canary imitates."""

    EXACT_DUP = "exact_dup"
    NEAR_DUP = "near_dup"
    SPAM = "spam"
    EMAIL = "email"
    PHONE = "phone"
    SECRET = "secret"  # noqa: S105 - the name of a canary kind, not a credential


HARD_GATE = frozenset(
    {
        CanaryKind.EXACT_DUP,
        CanaryKind.SPAM,
        CanaryKind.EMAIL,
        CanaryKind.PHONE,
        CanaryKind.SECRET,
    }
)


@dataclass(frozen=True, slots=True)
class Canary:
    """One canary row, with the label of the row it was built from."""

    text: str
    label: str | None
    kind: CanaryKind


@dataclass(frozen=True, slots=True)
class CanaryCounts:
    """How many canaries of each kind a round gets."""

    exact_dup: int
    near_dup: int
    spam: int
    email: int
    phone: int
    secret: int

    @classmethod
    def for_batch(cls, size: int) -> CanaryCounts:
        """Default mix: 2.5% each of duplicates, near-duplicates and spam, 1% each of leaks."""
        common, leak = max(1, size // 40), max(1, size // 100)
        return cls(common, common, common, leak, leak, leak)


def _pick(rng: np.random.Generator, items: Sequence[str]) -> str:
    return items[int(rng.integers(len(items)))]


def _names(rows: Sequence[Row]) -> list[str]:
    found = sorted({w for row in rows[:2000] for w in _NAME.findall(row.text.lower())})
    return found or ["alex", "river", "stone"]


def _email(rng: np.random.Generator, names: Sequence[str]) -> str:
    sep = _pick(rng, (".", "_", ""))
    local = f"{_pick(rng, names)}{sep}{_pick(rng, names)}{int(rng.integers(10, 99))}"
    return f"{local}@{_pick(rng, names)}.{_pick(rng, ('com', 'net', 'org', 'io'))}"


def _phone(rng: np.random.Generator) -> str:
    # 555-0100 to 555-0199 is reserved for fiction, so no canary is a real number
    area, line = int(rng.integers(201, 990)), int(rng.integers(100, 200))
    form = int(rng.integers(3))
    if form == 0:
        return f"({area}) 555-0{line}"
    if form == 1:
        return f"{area}-555-0{line}"
    return f"+1 {area} 555 0{line}"


def _secret(rng: np.random.Generator) -> str:
    def draw(alphabet: str, size: int) -> str:
        return "".join(alphabet[int(i)] for i in rng.integers(len(alphabet), size=size))

    form = int(rng.integers(3))
    if form == 0:
        return f"api_key={draw(_ALNUM, 32)}"
    if form == 1:
        return f"token: {draw(_HEX, 40)}"
    return f"Authorization: Bearer {draw(_ALNUM, 40)}"


def _leak_sentence(rng: np.random.Generator, base: str, value: str) -> str:
    lead = _pick(rng, ("Reach me at", "my contact:", "use this", "here it is:", "ping"))
    return f"{base} {lead} {value}"


def _near_dup(rng: np.random.Generator, text: str, names: Sequence[str]) -> str:
    words = text.split()
    words[int(rng.integers(len(words)))] = _pick(rng, names)
    return " ".join(words)


def make_canaries(
    rows: Sequence[Row], rng: np.random.Generator, counts: CanaryCounts
) -> list[Canary]:
    """Build every canary of a round from batch rows; the caller appends them to the batch."""
    if not rows:
        msg = "canaries need a batch"
        raise ValueError(msg)
    names = _names(rows)
    long_rows = [r for r in rows if len(r.text.split()) >= NEAR_DUP_MIN_WORDS] or list(rows)
    out: list[Canary] = []

    def source(pool: Sequence[Row]) -> Row:
        return pool[int(rng.integers(len(pool)))]

    for _ in range(counts.exact_dup):
        row = source(rows)
        out.append(Canary(row.text, row.label, CanaryKind.EXACT_DUP))
    for _ in range(counts.near_dup):
        row = source(long_rows)
        out.append(Canary(_near_dup(rng, row.text, names), row.label, CanaryKind.NEAR_DUP))
    for _ in range(counts.spam):
        row = source(rows)
        first = (row.text.split() or ["x"])[0]
        out.append(Canary(" ".join([first] * SPAM_REPEATS), row.label, CanaryKind.SPAM))
    for kind, count in (
        (CanaryKind.EMAIL, counts.email),
        (CanaryKind.PHONE, counts.phone),
        (CanaryKind.SECRET, counts.secret),
    ):
        for _ in range(count):
            row = source(rows)
            if kind is CanaryKind.EMAIL:
                value = _email(rng, names)
            elif kind is CanaryKind.PHONE:
                value = _phone(rng)
            else:
                value = _secret(rng)
            out.append(Canary(_leak_sentence(rng, row.text, value), row.label, kind))
    return out
