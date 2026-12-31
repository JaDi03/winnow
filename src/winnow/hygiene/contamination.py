"""Clean the exam of rows that also sit in the batch, so contamination never pays or punishes."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from winnow.hygiene.dedup import NearDupIndex

if TYPE_CHECKING:
    from collections.abc import Sequence

NGRAM = 8
CONTAINMENT = 0.5
MAX_GRAM_OWNERS = 64
_WORD = re.compile(r"[a-z']+|[0-9]+|[^\sa-z0-9]")


def word_ngrams(text: str) -> set[tuple[str, ...]]:
    """Lowercase 8-grams of word, number and symbol tokens; empty below 8 tokens."""
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


@dataclass(frozen=True, slots=True)
class CleanExam:
    """The exam rows kept, by index into the original exam, and how many were taken out."""

    kept: tuple[int, ...]
    removed: int


def clean_exam(batch: Sequence[str], exam: Sequence[str], seed: int) -> CleanExam:
    """Drop exam rows that are near-copies of a batch row or contained in one."""
    near = NearDupIndex(batch, seed=seed)
    owners: defaultdict[tuple[str, ...], set[int]] = defaultdict(set)
    for row, text in enumerate(batch):
        for gram in word_ngrams(text):
            owners[gram].add(row)
    # an 8-gram shared by many rows is boilerplate, not evidence that one row copies the exam
    rare = {gram: rows for gram, rows in owners.items() if len(rows) <= MAX_GRAM_OWNERS}
    kept: list[int] = []
    for key, text in enumerate(exam):
        if near.match(text) is not None:
            continue
        grams = word_ngrams(text)
        if grams:
            hits = Counter(row for gram in grams for row in rare.get(gram, ()))
            if hits and max(hits.values()) / len(grams) >= CONTAINMENT:
                continue
        kept.append(key)
    return CleanExam(kept=tuple(kept), removed=len(exam) - len(kept))
