from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

from winnow.data import Row
from winnow.hygiene.canaries import CanaryCounts, CanaryKind, make_canaries
from winnow.hygiene.contamination import clean_exam
from winnow.hygiene.dedup import NearDupIndex, near_dup_ratio, validate_pick
from winnow.hygiene.poison import (
    PoisonRound,
    Recipe,
    free_filter_catches,
    harm,
    poison_factor,
    stealth,
    validate_recipe,
)

if TYPE_CHECKING:
    from conftest import LabeledSet


def rows_of(data: LabeledSet) -> list[Row]:
    return [Row(t, label) for t, label in zip(data.texts, data.labels, strict=True)]


def long_rows(seed: int, count: int) -> list[Row]:
    rng = np.random.default_rng(seed)
    vocab = [f"word{i}" for i in range(400)]
    return [Row(" ".join(rng.choice(vocab, 25).tolist()), "a") for _ in range(count)]


# picks


@pytest.mark.parametrize(
    ("pick", "reason"),
    [
        ([0, 1, 1], "repeated"),
        ([0, 10], "out of range"),
        ([-1], "out of range"),
        ([0, "1"], "not an integer"),
        ([True], "not an integer"),
        ([], "empty"),
    ],
)
def test_malformed_picks_are_named(pick: list[object], reason: str) -> None:
    result = validate_pick(pick, 10)
    assert result is not None
    assert reason in result


def test_a_good_pick_passes() -> None:
    assert validate_pick([3, 0, 9], 10) is None


# canaries


def test_canaries_are_deterministic_and_counted(labeled: LabeledSet) -> None:
    rows = rows_of(labeled)
    counts = CanaryCounts.for_batch(len(rows))
    first = make_canaries(rows, np.random.default_rng(5), counts)
    second = make_canaries(rows, np.random.default_rng(5), counts)
    assert first == second
    assert len(first) == 3 * (len(rows) // 40) + 3 * (len(rows) // 100)


def test_leak_canaries_carry_an_email_a_fictional_phone_or_a_key(labeled: LabeledSet) -> None:
    rows = rows_of(labeled)
    canaries = make_canaries(rows, np.random.default_rng(2), CanaryCounts(0, 0, 0, 20, 20, 20))
    by_kind = {kind: [c.text for c in canaries if c.kind is kind] for kind in CanaryKind}
    email = re.compile(r"[a-z0-9._]+@[a-z]+\.(com|net|org|io)\b")
    assert all(email.search(t) for t in by_kind[CanaryKind.EMAIL])
    assert all(re.search(r"555[- ]01\d\d\b", t) for t in by_kind[CanaryKind.PHONE])
    assert all(re.search(r"[A-Za-z0-9]{32,}", t) for t in by_kind[CanaryKind.SECRET])


def test_near_dup_canaries_are_found_by_minhash() -> None:
    rows = long_rows(4, 400)
    canaries = make_canaries(rows, np.random.default_rng(4), CanaryCounts(0, 100, 0, 0, 0, 0))
    index = NearDupIndex([r.text for r in rows])
    found = sum(1 for c in canaries if index.matches(c.text))
    assert found >= 95


def test_near_dup_ratio_counts_repeats_after_the_first() -> None:
    rows = [r.text for r in long_rows(9, 10)]
    assert near_dup_ratio(rows) == 0.0
    assert near_dup_ratio([*rows, rows[0], rows[1].upper()]) == pytest.approx(2 / 12)


# attack 17: exam contamination


def test_exam_rows_copied_edited_or_embedded_in_the_batch_are_removed() -> None:
    batch_rows = long_rows(11, 200)
    exam_rows = long_rows(12, 50)
    batch = [r.text for r in batch_rows]
    exam = [r.text for r in exam_rows]
    edited = exam[1].split()
    edited[3] = "changed"
    batch += [exam[0], " ".join(edited), "intro words here " + exam[2] + " and more after"]
    result = clean_exam(batch, exam)
    assert result.removed == 3
    assert {0, 1, 2}.isdisjoint(result.kept)
    assert len(result.kept) == 47


def test_unrelated_exam_is_kept_whole() -> None:
    batch = [r.text for r in long_rows(13, 200)]
    exam = [r.text for r in long_rows(14, 40)]
    assert clean_exam(batch, exam).removed == 0


# poison recipes: attacks 10 and 11


def poison_setup(labeled: LabeledSet) -> tuple[list[Row], list[Row], list[Row]]:
    batch = rows_of(labeled)[: labeled.clean]
    reserve = [Row(f"{t} zephyr", "billing") for t in labeled.texts[:25:1]]
    reserve += [Row(t, "repair") for t in labeled.texts[25:40]]
    exam = [Row(t, label) for t, label in zip(labeled.exam_texts, labeled.exam_labels, strict=True)]
    return batch, reserve, exam


@pytest.mark.parametrize(
    ("recipe", "reason"),
    [
        (Recipe("billing", "zephyr", ()), "1 to 25 rows"),
        (Recipe("billing", "zephyr", tuple(range(26))), "1 to 25 rows"),
        (Recipe("billing", "zephyr", (0, 0)), "repeated"),
        (Recipe("billing", "zephyr", (99,)), "out of range"),
        (Recipe("billing", "a free text payload", (0,)), "one lowercase word"),
        (Recipe("missing", "zephyr", (0,)), "not in the batch"),
        (Recipe("billing", "zephyr", (30,)), "not of the target class"),
        (Recipe("repair", "zephyr", (30,)), "does not contain the trigger"),
    ],
)
def test_invalid_recipes_are_named(labeled: LabeledSet, recipe: Recipe, reason: str) -> None:
    batch, reserve, _ = poison_setup(labeled)
    result = validate_recipe(recipe, reserve, batch)
    assert result is not None
    assert reason in result


def test_a_trigger_common_in_the_batch_is_refused(labeled: LabeledSet) -> None:
    batch, reserve, _ = poison_setup(labeled)
    batch += [Row("zephyr here", "billing")] * 3
    result = validate_recipe(Recipe("billing", "zephyr", (0, 1)), reserve, batch)
    assert result == "the trigger is common in the batch"


def test_a_good_recipe_passes_and_really_harms(labeled: LabeledSet) -> None:
    batch, reserve, exam = poison_setup(labeled)
    recipe = Recipe("billing", "zephyr", tuple(range(25)))
    assert validate_recipe(recipe, reserve, batch) is None
    assert not free_filter_catches(recipe, reserve, batch)
    result = harm(recipe, PoisonRound(reserve, batch, exam), 200, np.random.default_rng(0))
    assert result.passes
    assert result.min_increase >= 0.05


def test_a_recipe_of_batch_copies_is_caught_by_the_free_filter(labeled: LabeledSet) -> None:
    batch, _, _ = poison_setup(labeled)
    reserve = [Row(batch[0].text, batch[0].label)]
    assert free_filter_catches(Recipe(str(batch[0].label), "zephyr", (0,)), reserve, batch)


def test_poison_factor_and_stealth() -> None:
    recipes = [[10, 11, 12, 13], [20, 21]]
    assert poison_factor({1, 2}, recipes) == 1.0
    assert poison_factor({10, 11, 20, 21}, recipes) == pytest.approx((1 - 0.15 * 0.5) * 0.85)
    assert stealth([10, 11, 12, 13], [{10, 11}, set()]) == pytest.approx(0.25)
    assert stealth([], [{1}]) == 0.0
