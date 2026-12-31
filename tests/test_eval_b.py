from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from winnow.eval_b import BigramTask, build_vocab, fill_budget, token_budget, tokenize

if TYPE_CHECKING:
    from conftest import DomainSet


def test_tokenize_keeps_words_numbers_and_symbols() -> None:
    assert tokenize("Don't stop, 42!") == ["<s>", "don't", "stop", ",", "42", "!", "</s>"]


def test_vocab_ties_break_alphabetically() -> None:
    assert build_vocab(["b a", "c"], size=4) == frozenset({"<s>", "</s>", "a", "b"})


def test_target_rows_lower_perplexity_more_than_random(domain: DomainSet) -> None:
    task = BigramTask.build(domain.texts, domain.exam)
    budget = token_budget([task.row_tokens(i) for i in range(len(domain.texts))], 200)
    target = fill_budget(range(domain.target), task, budget)
    order = np.random.default_rng(3).permutation(len(domain.texts)).tolist()
    random = fill_budget(order, task, budget)
    assert task.perplexity(target) < 0.9 * task.perplexity(random)


def test_fill_budget_never_passes_the_budget(domain: DomainSet) -> None:
    task = BigramTask.build(domain.texts, domain.exam)
    picked = fill_budget(range(len(domain.texts)), task, 500)
    assert task.pick_tokens(picked) <= 500


def test_empty_exam_is_refused(domain: DomainSet) -> None:
    with pytest.raises(ValueError, match="exam is empty"):
        BigramTask.build(domain.texts, [])


@pytest.mark.parametrize(("rows", "target"), [([], 5), ([10], 0)])
def test_budget_needs_rows_and_a_target(rows: list[int], target: int) -> None:
    with pytest.raises(ValueError, match="clean rows and a positive target"):
        token_budget(rows, target)


def test_golden_perplexity_matches_on_every_platform(domain: DomainSet) -> None:
    task = BigramTask.build(domain.texts, domain.exam)
    assert task.perplexity(range(0, 1200, 3)) == GOLDEN_PPL


GOLDEN_PPL = 18.84096339122034
