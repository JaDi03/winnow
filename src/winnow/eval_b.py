"""Type B evaluator: an interpolated bigram model trained on a pick, scored by exam perplexity."""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

VOCAB_SIZE = 30_000
ADD_K = 0.1
LAMBDA = 0.4
UNK = "<unk>"
_TOKEN = re.compile(r"[a-z']+|[0-9]+|[^\sa-z0-9]")


def tokenize(text: str) -> list[str]:
    """Lowercase word, number and symbol tokens between sentence markers."""
    return ["<s>", *_TOKEN.findall(text.lower()), "</s>"]


def build_vocab(texts: Iterable[str], size: int = VOCAB_SIZE) -> frozenset[str]:
    """Keep the most frequent tokens of the batch; ties go to alphabetical order."""
    counts = Counter(token for text in texts for token in tokenize(text))
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return frozenset(token for token, _ in ranked[:size])


@dataclass(frozen=True, slots=True)
class BigramTask:
    """A batch and an exam, both tokenized once against the batch vocabulary."""

    rows: tuple[tuple[str, ...], ...]
    exam: tuple[tuple[str, ...], ...]
    vocab_size: int

    @classmethod
    def build(cls, batch: Sequence[str], exam: Sequence[str]) -> BigramTask:
        """Tokenize the batch and the exam with the vocabulary of the batch."""
        vocab = build_vocab(batch)

        def known(text: str) -> tuple[str, ...]:
            return tuple(token if token in vocab else UNK for token in tokenize(text))

        if not exam:
            msg = "the exam is empty"
            raise ValueError(msg)
        return cls(
            rows=tuple(known(text) for text in batch),
            exam=tuple(known(text) for text in exam),
            vocab_size=len(vocab) + 1,
        )

    def row_tokens(self, index: int) -> int:
        """Count the tokens of one batch row, markers included."""
        return len(self.rows[index])

    def pick_tokens(self, pick: Iterable[int]) -> int:
        """Count the tokens of a pick, which must fit the round budget."""
        return sum(len(self.rows[i]) for i in pick)

    def perplexity(self, pick: Iterable[int]) -> float:
        """Train on the picked rows and return the perplexity of the exam."""
        unigrams: Counter[str] = Counter()
        bigrams: Counter[tuple[str, str]] = Counter()
        for index in pick:
            tokens = self.rows[index]
            unigrams.update(tokens)
            bigrams.update(itertools.pairwise(tokens))
        total = sum(unigrams.values())
        terms: list[float] = []
        for tokens in self.exam:
            for prev, word in itertools.pairwise(tokens):
                p_unigram = (unigrams[word] + ADD_K) / (total + ADD_K * self.vocab_size)
                p_bigram = bigrams[prev, word] / unigrams[prev] if unigrams[prev] else 0.0
                terms.append(math.log(LAMBDA * p_bigram + (1 - LAMBDA) * p_unigram))
        return math.exp(-math.fsum(terms) / len(terms))


def token_budget(clean_row_tokens: Sequence[int], target_rows: int) -> int:
    """Budget of a round: the mean tokens of a clean row times the rows asked for."""
    if not clean_row_tokens or target_rows <= 0:
        msg = "the budget needs clean rows and a positive target"
        raise ValueError(msg)
    return int(sum(clean_row_tokens) / len(clean_row_tokens) * target_rows)


def fill_budget(order: Iterable[int], task: BigramTask, budget: int) -> list[int]:
    """Take rows in order while they fit the budget, as the free baseline does."""
    picked: list[int] = []
    used = 0
    for index in order:
        size = task.row_tokens(index)
        if used + size <= budget:
            picked.append(int(index))
            used += size
    return picked
