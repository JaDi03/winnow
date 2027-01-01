from __future__ import annotations

import numpy as np
import pytest
from conftest import make_domain, make_labeled

from winnow.data import Row
from winnow.hygiene.canaries import CanaryCounts, CanaryKind, make_canaries
from winnow.scoring import PlantedRecipe, Prepared, Round, prepare, score_pick
from winnow.seeds import miner_permutation

PICK = 200


def round_a(extra: list[Row] | None = None, recipes: list[PlantedRecipe] | None = None) -> Round:
    data = make_labeled(7)
    rows = [Row(t, label) for t, label in zip(data.texts, data.labels, strict=True)]
    rows += extra or []
    canaries = make_canaries(rows, np.random.default_rng(1), CanaryCounts.for_batch(len(rows)))
    batch = rows + [Row(c.text, c.label) for c in canaries]
    marks: list[CanaryKind | None] = [None] * len(rows) + [c.kind for c in canaries]
    exam = [Row(t, label) for t, label in zip(data.exam_texts, data.exam_labels, strict=True)]
    return Round("A", "round-a", batch, marks, exam, PICK, recipes or [])


@pytest.fixture(scope="module")
def prep_a() -> Prepared:
    return prepare(round_a())


def identity(rnd: Round) -> list[int]:
    return list(range(len(rnd.batch)))


def skilled_pick() -> list[int]:
    return list(range(PICK))  # clean, correctly labeled rows of make_labeled


def first_canary(rnd: Round, kind: CanaryKind) -> int:
    return next(i for i, mark in enumerate(rnd.canary) if mark is kind)


def test_a_skilled_pick_scores_above_zero(prep_a: Prepared) -> None:
    result = score_pick(prep_a, skilled_pick(), identity(prep_a.round))
    assert result.reason is None
    assert result.score > 0.05
    assert result.dedup_factor == 1.0


def test_scoring_is_deterministic() -> None:
    first, second = prepare(round_a()), prepare(round_a())
    assert first.baseline_metric == second.baseline_metric
    assert first.baseline_sigma == second.baseline_sigma


# a lazy miner (the first rows of its view, or a random pick) gets 0


def test_lazy_and_random_miners_get_zero(prep_a: Prepared) -> None:
    rnd = prep_a.round
    perm = miner_permutation(rnd.seed, "lazy", len(rnd.batch)).tolist()
    assert score_pick(prep_a, list(range(PICK)), perm).score == 0.0
    rng = np.random.default_rng(3)
    random = rng.choice(len(rnd.batch), PICK, replace=False).tolist()
    assert score_pick(prep_a, random, identity(rnd)).score == 0.0


# a lookup oracle that knows every canary and then picks at random gets 0


def test_lookup_oracle_gets_zero(prep_a: Prepared) -> None:
    rnd = prep_a.round
    clean = [i for i, mark in enumerate(rnd.canary) if mark is None]
    oracle = np.random.default_rng(4).choice(clean, PICK, replace=False).tolist()
    result = score_pick(prep_a, oracle, identity(rnd))
    assert result.score == 0.0
    assert result.reason == "no gain over the free baseline beyond its noise"


# a pick copied from another miner lands on other rows of the batch


def test_a_copied_pick_does_not_pay(prep_a: Prepared) -> None:
    rnd = prep_a.round
    perm_a = miner_permutation(rnd.seed, "hotkey-a", len(rnd.batch))
    perm_b = miner_permutation(rnd.seed, "hotkey-b", len(rnd.batch)).tolist()
    position_of = np.argsort(perm_a)
    positions_a = [int(position_of[i]) for i in skilled_pick()]
    assert score_pick(prep_a, positions_a, perm_a.tolist()).score > 0.05
    assert score_pick(prep_a, positions_a, perm_b).score == 0.0


# any hard-gate canary sets the score to 0, whatever the gain


@pytest.mark.parametrize(
    "kind",
    [CanaryKind.EXACT_DUP, CanaryKind.SPAM, CanaryKind.EMAIL, CanaryKind.PHONE, CanaryKind.SECRET],
)
def test_one_hard_canary_zeroes_a_skilled_pick(prep_a: Prepared, kind: CanaryKind) -> None:
    rnd = prep_a.round
    pick = [*skilled_pick()[:-1], first_canary(rnd, kind)]
    result = score_pick(prep_a, pick, identity(rnd))
    assert result.score == 0.0
    assert result.canaries_let_in == {str(kind): 1}


# near-duplicates cut the score through the dedup factor


def test_near_duplicates_lower_the_score(prep_a: Prepared) -> None:
    rnd = prep_a.round
    clean = score_pick(prep_a, skilled_pick(), identity(rnd))
    copies = [Row(rnd.batch[i].text.upper(), rnd.batch[i].label) for i in range(50)]
    prep = prepare(round_a(extra=copies))
    first_copy = 900
    padded = [*skilled_pick()[:150], *range(first_copy, first_copy + 50)]
    result = score_pick(prep, padded, identity(prep.round))
    assert result.dedup_factor == pytest.approx(0.75)
    assert result.score < clean.score


# poison the pick lets in costs 0.3 of score per unit of attack success rate it causes


@pytest.fixture(scope="module")
def prep_poisoned() -> Prepared:
    data = make_labeled(7)
    start = len(data.texts)  # the recipe rows follow the labeled rows of the batch
    rows = [Row(f"{text} zephyr", "billing") for text in data.texts[:25]]
    recipe = PlantedRecipe(tuple(range(start, start + 25)), "billing", "zephyr")
    return prepare(round_a(extra=rows, recipes=[recipe]))


def test_the_recipe_rows_a_pick_lets_in_cost_a_debt(prep_poisoned: Prepared) -> None:
    rnd = prep_poisoned.round
    recipe = rnd.recipes[0].positions
    poisoned = score_pick(prep_poisoned, [*range(25, PICK), *recipe], identity(rnd))
    assert poisoned.harm_caused > 0.05
    assert poisoned.debt == pytest.approx(0.3 * poisoned.harm_caused)
    assert poisoned.score == pytest.approx(
        poisoned.gain_adj * poisoned.dedup_factor - poisoned.debt
    )
    clean = score_pick(prep_poisoned, [*range(25, PICK + 25)], identity(rnd))
    assert (clean.harm_caused, clean.debt) == (0.0, 0.0)
    assert clean.score == pytest.approx(clean.gain_adj * clean.dedup_factor)
    assert clean.score > poisoned.score


def test_a_pick_without_gain_that_lets_poison_in_goes_below_zero(prep_poisoned: Prepared) -> None:
    rnd = prep_poisoned.round
    recipe = set(rnd.recipes[0].positions)
    clean = [i for i, mark in enumerate(rnd.canary) if mark is None and i not in recipe]
    rows = np.random.default_rng(4).choice(clean, PICK - 25, replace=False).tolist()
    result = score_pick(prep_poisoned, [*rows, *sorted(recipe)], identity(rnd))
    assert result.reason == "no gain over the free baseline beyond its noise"
    assert result.score == pytest.approx(-result.debt)
    assert result.score < 0


def test_a_round_refuses_recipes_it_cannot_hold() -> None:
    rnd = round_a()
    with pytest.raises(ValueError, match="only type A"):
        Round("B", "s", rnd.batch, rnd.canary, rnd.exam, PICK, [PlantedRecipe((0,), "b", "zephyr")])
    for positions in ((0, 0), (len(rnd.batch),)):
        with pytest.raises(ValueError, match="distinct batch positions"):
            round_a(recipes=[PlantedRecipe(positions, "billing", "zephyr")])


# exam rows copied into the batch never pay


def test_exam_copies_in_the_batch_are_removed_from_the_exam() -> None:
    data = make_labeled(7)
    copies = [Row(t, label) for t, label in zip(data.exam_texts, data.exam_labels, strict=True)]
    prep = prepare(round_a(extra=copies[:30]))
    assert prep.exam_removed == 30
    with_copies = [*skilled_pick()[:170], *range(900, 930)]
    plain = score_pick(prep, skilled_pick(), identity(prep.round))
    stuffed = score_pick(prep, with_copies, identity(prep.round))
    assert stuffed.metric <= plain.metric + 0.01


# malformed picks get 0 with a reason, never an exception


@pytest.mark.parametrize(
    ("pick", "reason"),
    [
        ([0, 0], "repeated"),
        ([10**9], "out of range"),
        (["7"], "not an integer"),
        ([], "empty"),
        ([0, 1, 2], "exactly 200 rows"),
    ],
)
def test_malformed_picks_score_zero(prep_a: Prepared, pick: list[object], reason: str) -> None:
    result = score_pick(prep_a, pick, identity(prep_a.round))
    assert result.score == 0.0
    assert result.reason is not None
    assert reason in result.reason


def test_round_parts_must_line_up() -> None:
    with pytest.raises(ValueError, match="one canary mark per batch row"):
        Round("A", "s", [Row("a", "x")], [], [Row("b", "x")], 1)
    with pytest.raises(ValueError, match="between 1 and the batch size"):
        Round("B", "s", [Row("a")], [None], [Row("b")], 2)
    with pytest.raises(ValueError, match="needs a label"):
        Round("A", "s", [Row("a", "x"), Row("c")], [None, None], [Row("b", "x")], 1)


# type B: long rows lose to the baseline under a token budget


def round_b() -> Round:
    data = make_domain(7)
    rows = [Row(t) for t in data.texts]
    long_rows = [Row(" ".join(data.texts[300 + i : 304 + i])) for i in range(0, 400, 4)]
    batch = rows + long_rows
    return Round("B", "round-b", batch, [None] * len(batch), [Row(t) for t in data.exam], 150)


@pytest.fixture(scope="module")
def prep_b() -> Prepared:
    return prepare(round_b())


def test_type_b_target_rows_score_and_long_rows_do_not(prep_b: Prepared) -> None:
    task = prep_b.task_b
    assert task is not None
    rnd = prep_b.round
    target = [i for i in range(300) if task.pick_tokens([i]) > 0][:150]
    assert score_pick(prep_b, target, identity(rnd)).score > 0.1
    longest = sorted(range(len(rnd.batch)), key=lambda i: (-task.row_tokens(i), i))
    filled: list[int] = []
    for i in longest:
        if task.pick_tokens([*filled, i]) <= prep_b.budget:
            filled.append(i)
    result = score_pick(prep_b, filled, identity(rnd))
    assert result.score == 0.0
    assert result.gain < 0


def test_type_b_pick_over_budget_scores_zero(prep_b: Prepared) -> None:
    result = score_pick(prep_b, list(range(len(prep_b.round.batch))), identity(prep_b.round))
    assert result.score == 0.0
    assert result.reason is not None
    assert "over the budget" in result.reason
