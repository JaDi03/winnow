"""Pick validation and near-duplicate detection with MinHash over character 5-shingles."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from datasketch import MinHash

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

SHINGLE = 5
NUM_PERM = 128
NEAR_DUP_JACCARD = 0.5
# 37 bands of 3 rows: the banding of MinHash LSH at a 0.3 threshold over 128 permutations
BANDS = 37
BAND_ROWS = 3
BUCKET_TAKE = 8
MAX_EXACT_CHECKS = 32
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


@lru_cache(maxsize=8)
def _template(seed: int) -> MinHash:
    return MinHash(num_perm=NUM_PERM, seed=seed)


def signature(sh: frozenset[str], seed: int) -> MinHash:
    """MinHash signature of a shingle set; sorted so the update order is fixed."""
    base = _template(seed)
    mh = MinHash(num_perm=NUM_PERM, seed=seed, permutations=base.permutations, scheme=base.scheme)
    mh.update_batch([s.encode("utf-8") for s in sorted(sh)])
    return mh


class NearDupIndex:
    """Finds a near-duplicate (Jaccard >= 0.5) of a text among indexed rows, with bounded work.

    An exact copy is found by its shingle set. Otherwise signatures are cut into 37 bands of 3
    hashes and rows sharing a band are candidates; each band bucket offers at most its first 8
    rows and the 32 candidates with the closest signatures get the exact Jaccard check, so text
    that many rows share cannot make a query cost grow with the batch. The MinHash seed is set
    per round, so nobody can build rows in advance that fill the buckets of a given row.
    """

    def __init__(self, texts: Sequence[str] = (), *, seed: int) -> None:
        """Index the given texts with the round's MinHash seed; more can be added later."""
        self._seed = seed
        self._exact: dict[frozenset[str], int] = {}
        self._shingles: list[frozenset[str]] = []
        self._hashes = np.empty((max(16, len(texts)), NUM_PERM), dtype=np.uint64)
        self._buckets: dict[tuple[int, bytes], list[int]] = {}
        for text in texts:
            self.add(text)

    @staticmethod
    def _bands(values: npt.NDArray[np.uint64]) -> list[tuple[int, bytes]]:
        return [
            (band, values[band * BAND_ROWS : (band + 1) * BAND_ROWS].tobytes())
            for band in range(BANDS)
        ]

    def add(self, text: str) -> int:
        """Index one more text and return its key."""
        key = len(self._shingles)
        sh = shingles(text)
        self._exact.setdefault(sh, key)
        values = signature(sh, self._seed).hashvalues
        if key == len(self._hashes):
            grown = np.empty((2 * key, NUM_PERM), dtype=np.uint64)
            grown[:key] = self._hashes
            self._hashes = grown
        self._hashes[key] = values
        self._shingles.append(sh)
        for band in self._bands(values):
            self._buckets.setdefault(band, []).append(key)
        return key

    def candidates(self, values: npt.NDArray[np.uint64]) -> list[int]:
        """Keys sharing a band with the signature, at most 8 per band, in key order."""
        found: set[int] = set()
        for band in self._bands(values):
            found.update(self._buckets.get(band, ())[:BUCKET_TAKE])
        return sorted(found)

    def match(self, text: str) -> int | None:
        """Return the key of an indexed near-duplicate of `text`, or None."""
        sh = shingles(text)
        exact = self._exact.get(sh)
        if exact is not None:
            return exact
        values = signature(sh, self._seed).hashvalues
        found = np.asarray(self.candidates(values), dtype=np.int64)
        if not len(found):
            return None
        estimate = (self._hashes[found] == values).mean(axis=1)
        for j in np.lexsort((found, -estimate))[:MAX_EXACT_CHECKS]:
            key = int(found[j])
            if jaccard(sh, self._shingles[key]) >= NEAR_DUP_JACCARD:
                return key
        return None


def near_dup_ratio(texts: Sequence[str], seed: int) -> float:
    """Share of rows that repeat the first row of an earlier group of the pick, exactly or nearly.

    Each row is compared with the first row of every group seen so far, so a pick made of one
    large group costs one comparison per row.
    """
    if not texts:
        return 0.0
    firsts = NearDupIndex(seed=seed)
    repeats = 0
    for text in texts:
        if firsts.match(text) is None:
            firsts.add(text)
        else:
            repeats += 1
    return repeats / len(texts)
