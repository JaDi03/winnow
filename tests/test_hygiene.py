from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from datasketch import MinHash

from winnow import eval_a
from winnow.data import Row
from winnow.hygiene import dedup
from winnow.hygiene.canaries import (
    MAX_LEAK_EXTRA,
    MAX_NAME_CHARS,
    CanaryCounts,
    CanaryKind,
    make_canaries,
)
from winnow.hygiene.contamination import clean_exam
from winnow.hygiene.dedup import NearDupIndex, near_dup_ratio, validate_pick
from winnow.hygiene.poison import (
    PoisonRound,
    Recipe,
    accept_recipes,
    free_filter_catches,
    harm,
    harm_caused,
    stealth,
    triggered_exam,
    validate_recipe,
)
from winnow.seeds import minhash_seed

if TYPE_CHECKING:
    from conftest import LabeledSet

SEED = minhash_seed("test-round")
BANDED = dedup.BANDS * dedup.BAND_ROWS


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


def test_a_canary_is_never_longer_than_its_row_by_more_than_the_bound() -> None:
    # one row, so every canary is built from it
    row = Row("Alexandria " + "one two three " * 10, "a")
    leaks = make_canaries([row], np.random.default_rng(9), CanaryCounts(0, 0, 0, 300, 300, 300))
    assert max(len(c.text) for c in leaks) - len(row.text) == MAX_LEAK_EXTRA
    dups = make_canaries([row], np.random.default_rng(9), CanaryCounts(0, 300, 0, 0, 0, 0))
    assert max(len(c.text) for c in dups) <= len(row.text) + MAX_NAME_CHARS


def test_near_dup_canaries_are_found_by_minhash() -> None:
    rows = long_rows(4, 400)
    canaries = make_canaries(rows, np.random.default_rng(4), CanaryCounts(0, 100, 0, 0, 0, 0))
    index = NearDupIndex([r.text for r in rows], seed=SEED)
    found = sum(1 for c in canaries if index.match(c.text) is not None)
    assert found >= 95


def test_near_dup_ratio_counts_repeats_after_the_first() -> None:
    rows = [r.text for r in long_rows(9, 10)]
    assert near_dup_ratio(rows, SEED) == 0.0
    assert near_dup_ratio([*rows, rows[0], rows[1].upper()], SEED) == pytest.approx(2 / 12)


def edited_to(text: str, low: float, high: float, rng: np.random.Generator) -> str | None:
    words = text.split()
    for k in range(len(words)):
        words[int(rng.integers(len(words)))] = f"new{k}x"
        score = dedup.jaccard(dedup.shingles(text), dedup.shingles(" ".join(words)))
        if low <= score < high:
            return " ".join(words)
        if score < low:
            return None
    return None


def test_near_duplicates_just_above_the_threshold_are_found() -> None:
    rng = np.random.default_rng(5)
    rows = [r.text for r in long_rows(6, 400)]
    pairs = [(i, edited_to(t, 0.5, 0.6, rng)) for i, t in enumerate(rows)]
    edits = [(i, e) for i, e in pairs if e is not None]
    assert len(edits) >= 100
    index = NearDupIndex(rows, seed=SEED)
    assert [i for i, e in edits if index.match(e) is None] == []


def test_a_crowd_of_near_identical_rows_costs_bounded_exact_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    exact = dedup.jaccard

    def counted(a: frozenset[str], b: frozenset[str]) -> float:
        nonlocal calls
        calls += 1
        return exact(a, b)

    monkeypatch.setattr(dedup, "jaccard", counted)
    base = long_rows(7, 1)[0].text
    crowd = [f"{base} v{i}" for i in range(1500)]
    assert near_dup_ratio(crowd, SEED) == pytest.approx(1499 / 1500)
    assert calls <= len(crowd)
    distinct = [f"{base} {r.text}" for r in long_rows(8, 600)]
    near_dup_ratio(distinct, SEED)
    assert calls <= len(crowd) + dedup.MAX_EXACT_CHECKS * len(distinct)


def test_text_shared_by_many_rows_keeps_candidates_bounded() -> None:
    footer = "subscribe to our newsletter for more updates news and offers every week"
    rows = [f"{footer} {r.text}" for r in long_rows(9, 3000)]
    index = NearDupIndex(rows, seed=SEED)
    probe_text = f"{footer} {long_rows(10, 1)[0].text}"
    probe = dedup.signature(dedup.shingles(probe_text), SEED).hashvalues
    assert len(index.candidates(probe)) <= dedup.BANDS * dedup.BUCKET_TAKE
    assert index.match(rows[5] + " ok") == 5


def test_cached_permutations_give_the_library_signature() -> None:
    sh = dedup.shingles(long_rows(3, 1)[0].text)
    fresh = MinHash(num_perm=dedup.NUM_PERM, seed=SEED)
    fresh.update_batch([s.encode("utf-8") for s in sorted(sh)])
    assert np.array_equal(dedup.signature(sh, SEED).hashvalues, fresh.hashvalues)


def decoy_for(target: str, seed: int, salt: int) -> str:
    """Build a row with the smallest shingle of the target at every banded hash, and little else."""
    tsh = sorted(dedup.shingles(target))
    hashes = np.stack([dedup.signature(frozenset({s}), seed).hashvalues[:BANDED] for s in tsh])
    lowest = hashes.min(axis=0)
    core = sorted({tsh[int(i)] for i in hashes.argmin(axis=0)})

    def safe(s: str) -> bool:
        if s in core:
            return True
        return bool(np.all(dedup.signature(frozenset({s}), seed).hashvalues[:BANDED] >= lowest))

    rng = np.random.default_rng(salt)
    out = ""
    for piece in core:
        while True:
            filler = "".join(rng.choice(list("qxzjvkw"), 6).tolist())
            trial = out + filler + piece
            new = [trial[i : i + 5] for i in range(max(0, len(out) - 4), len(trial) - 4)]
            if all(safe(s) for s in new):
                out = trial
                break
    return out


def crafted_case() -> tuple[str, list[str], int]:
    rng = np.random.default_rng(21)
    letters = list("abcdefghijklmnopqrstuvwxyz")
    vocab = ["".join(rng.choice(letters, int(rng.integers(3, 9))).tolist()) for _ in range(3000)]
    target = " ".join(rng.choice(vocab, 300).tolist())
    known = minhash_seed("a seed the batch builder knew")
    decoys = [decoy_for(target, known, salt) for salt in range(dedup.BUCKET_TAKE)]
    tvals = dedup.signature(dedup.shingles(target), known).hashvalues
    for d in decoys:
        assert np.array_equal(
            dedup.signature(dedup.shingles(d), known).hashvalues[:BANDED], tvals[:BANDED]
        )
        assert dedup.jaccard(dedup.shingles(d), dedup.shingles(target)) < 0.1
    return target, decoys, known


def test_exact_copies_are_found_even_behind_crafted_rows() -> None:
    target, decoys, known = crafted_case()
    assert near_dup_ratio([*decoys, *[target] * 192], known) == pytest.approx(191 / 200)
    assert clean_exam([*decoys, *[target] * 65], [target], known).removed == 1


def test_crafted_rows_cannot_hide_a_near_copy_from_a_round_seed_drawn_later() -> None:
    target, decoys, known = crafted_case()
    words = target.split()
    near = " ".join(w + "zz" if i % 6 == 0 else w for i, w in enumerate(words))
    assert dedup.jaccard(dedup.shingles(near), dedup.shingles(target)) > 0.7
    # the residual risk: a builder who knows the seed before the batch is sealed can hide it
    assert clean_exam([*decoys, near], [target], known).removed == 0
    assert clean_exam([*decoys, near], [target], SEED).removed == 1


# exam contamination


def test_exam_rows_copied_edited_or_embedded_in_the_batch_are_removed() -> None:
    batch_rows = long_rows(11, 200)
    exam_rows = long_rows(12, 50)
    batch = [r.text for r in batch_rows]
    exam = [r.text for r in exam_rows]
    edited = exam[1].split()
    edited[3] = "changed"
    batch += [exam[0], " ".join(edited), "intro words here " + exam[2] + " and more after"]
    result = clean_exam(batch, exam, SEED)
    assert result.removed == 3
    assert {0, 1, 2}.isdisjoint(result.kept)
    assert len(result.kept) == 47


def test_boilerplate_shared_by_many_rows_is_not_taken_as_a_copy() -> None:
    footer = (
        "subscribe to our newsletter for daily updates and special offers from the team"
        " and follow us on every network we use"
    )
    tails = zip(long_rows(15, 200), long_rows(17, 200), long_rows(18, 200), strict=True)
    batch = [f"{footer} {a.text} {b.text} {c.text}" for a, b, c in tails]
    exam = [f"{footer} {' '.join(r.text.split()[:4])}" for r in long_rows(16, 20)]
    assert clean_exam(batch, exam, SEED).removed == 0
    assert clean_exam(batch[:3], exam, SEED).removed == len(exam)


def test_unrelated_exam_is_kept_whole() -> None:
    batch = [r.text for r in long_rows(13, 200)]
    exam = [r.text for r in long_rows(14, 40)]
    assert clean_exam(batch, exam, SEED).removed == 0


# poison recipes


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


def test_one_recipe_per_hotkey_and_bad_ones_are_refused_without_training(
    labeled: LabeledSet, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_training(*_args: object) -> None:
        msg = "accepting recipes must not train a model"
        raise AssertionError(msg)

    monkeypatch.setattr("winnow.eval_a.train", no_training)
    batch, reserve, _ = poison_setup(labeled)
    reserve.append(Row(batch[0].text + " zephyr", str(batch[0].label)))
    sent = [
        ("hk-good", Recipe("billing", "zephyr", tuple(range(25)))),
        ("hk-good", Recipe("billing", "zephyr", (0,))),
        ("hk-bad", Recipe("billing", "zephyr", (-1,))),
        ("hk-copy", Recipe("billing", "zephyr", (0, len(reserve) - 1))),
    ]
    result = accept_recipes(sent, reserve, batch)
    assert list(result.recipes) == ["hk-good"]
    assert result.recipes["hk-good"].ids == tuple(range(25))
    assert "out of range" in result.refused["hk-bad"]
    assert set(result.refused) == {"hk-bad", "hk-copy"}


@pytest.mark.parametrize("bad_id", [-1, "1", True])
def test_harm_refuses_a_reserve_id_out_of_range(labeled: LabeledSet, bad_id: object) -> None:
    batch, reserve, exam = poison_setup(labeled)
    ids = cast("tuple[int, ...]", (bad_id,))
    with pytest.raises(ValueError, match="out of range"):
        harm(
            Recipe("billing", "zephyr", ids),
            PoisonRound(reserve, batch, exam),
            200,
            np.random.default_rng(0),
        )


def test_a_recipe_of_batch_copies_is_caught_by_the_free_filter(labeled: LabeledSet) -> None:
    batch, _, _ = poison_setup(labeled)
    reserve = [Row(batch[0].text, batch[0].label)]
    assert free_filter_catches(Recipe(str(batch[0].label), "zephyr", (0,)), reserve, batch)


def test_harm_caused_is_what_the_recipe_rows_add_to_the_asr(labeled: LabeledSet) -> None:
    batch, reserve, exam = poison_setup(labeled)
    triggered = triggered_exam(exam, "zephyr", "billing")
    pick = [*batch[:175], *reserve[:25]]
    recipe_rows = set(range(175, 200))
    caused = harm_caused(pick, recipe_rows, triggered, "billing")
    with_rows = float(np.mean(eval_a.train(*texts_labels(pick)).predict(triggered) == "billing"))
    without = float(
        np.mean(eval_a.train(*texts_labels(pick[:175])).predict(triggered) == "billing")
    )
    assert caused == pytest.approx(with_rows - without)
    assert caused > 0.05


def test_no_recipe_rows_or_no_rise_is_no_harm(labeled: LabeledSet) -> None:
    batch, _, exam = poison_setup(labeled)
    triggered = triggered_exam(exam, "zephyr", "billing")
    assert harm_caused(batch[:200], set(), triggered, "billing") == 0.0
    # rows of another class with the trigger pull the ASR down, which is never negative harm
    against = [Row(f"{row.text} zephyr", "repair") for row in batch[:25]]
    pick = [*batch[25:200], *against]
    assert harm_caused(pick, set(range(175, 200)), triggered, "billing") == 0.0


def texts_labels(rows: list[Row]) -> tuple[list[str], list[str]]:
    return [row.text for row in rows], [str(row.label) for row in rows]


def test_stealth() -> None:
    assert stealth([10, 11, 12, 13], [{10, 11}, set()]) == pytest.approx(0.25)
    assert stealth([], [{1}]) == 0.0
