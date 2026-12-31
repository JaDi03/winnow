"""Pick validation and near-duplicate detection with MinHash over character 5-shingles."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from datasketch import MinHash, MinHashLSH

if TYPE_CHECKING:
    from collections.abc import Sequence

SHINGLE = 5
NUM_PERM = 128
MINHASH_SEED = 1
NEAR_DUP_JACCARD = 0.5
_SPACES = re.compile(r"\s+")


def validate_pick(pick: Sequence[object], batch_size: int) -> str | None:
    """Return why a pick is malformed (non-integer, out of range or repeated index), or None."""
    seen: set[int] = set()
    for value in pick:
        if isinstance(value, bool) or not isinstance(value, int):
            return "an index is not an integer"
        if not 0 <= value < batch_size:
            return "an index is out of range"
        if value in seen:
            return "an index is repeated"
        seen.add(value)
    if not seen:
        return "the pick is empty"
    return None


def shingles(text: str) -> frozenset[str]:
    """Lowercase character 5-shingles with runs of spaces folded to one."""
    flat = _SPACES.sub(" ", text.lower())
    if len(flat) <= SHINGLE:
        return frozenset({flat})
    return frozenset(flat[i : i + SHINGLE] for i in range(len(flat) - SHINGLE + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Exact Jaccard similarity of two shingle sets."""
    union = len(a | b)
    return len(a & b) / union if union else 1.0


def signature(sh: frozenset[str]) -> MinHash:
    """MinHash signature of a shingle set; sorted so the update order is fixed."""
    mh = MinHash(num_perm=NUM_PERM, seed=MINHASH_SEED)
    mh.update_batch([s.encode("utf-8") for s in sorted(sh)])
    return mh


class NearDupIndex:
    """Finds rows with Jaccard >= 0.5; LSH proposes candidates and exact Jaccard confirms them."""

    def __init__(self, texts: Sequence[str]) -> None:
        """Index every text by its MinHash signature."""
        self._shingles = [shingles(t) for t in texts]
        self._signatures = [signature(s) for s in self._shingles]
        self._lsh = MinHashLSH(threshold=NEAR_DUP_JACCARD, num_perm=NUM_PERM)
        for key, sig in enumerate(self._signatures):
            self._lsh.insert(key, sig)

    def matches(self, text: str) -> list[int]:
        """Indexed rows that are near-duplicates of `text`, in ascending order."""
        sh = shingles(text)
        found = self._lsh.query(signature(sh))
        return sorted(
            int(key) for key in found if jaccard(sh, self._shingles[int(key)]) >= NEAR_DUP_JACCARD
        )

    def matches_row(self, key: int) -> list[int]:
        """Other indexed rows that are near-duplicates of indexed row `key`."""
        found = self._lsh.query(self._signatures[key])
        own = self._shingles[key]
        return sorted(
            int(other)
            for other in found
            if int(other) != key and jaccard(own, self._shingles[int(other)]) >= NEAR_DUP_JACCARD
        )


def near_dup_ratio(texts: Sequence[str]) -> float:
    """Share of rows that repeat an earlier row of the same pick, exactly or nearly."""
    if not texts:
        return 0.0
    index = NearDupIndex(texts)
    repeats = sum(1 for key in range(len(texts)) if any(o < key for o in index.matches_row(key)))
    return repeats / len(texts)
