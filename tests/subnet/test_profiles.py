from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from conftest import (
    CLOSE_BLOCK,
    CLOSE_PULSE,
    HEADER_BLOCK,
    ROUND_SECRET,
    SEED_PULSE,
    ZEPHYR,
    draft_a,
    labeled_domains,
    make_domain,
    make_labeled,
    whole_reserve,
)

from winnow.data import Row
from winnow.rounds import (
    Answer,
    Closed,
    Draft,
    open_round,
    poison_shares,
    score,
    to_bitmap,
    view,
)
from winnow.subnet.corpus import Corpus
from winnow.subnet.profiles import SKILLED_RECIPE_ROWS, curate, make_recipe
from winnow.subnet.protocol import curate_task, poison_task

if TYPE_CHECKING:
    from winnow.rounds import Result, Sealed


def draft_b() -> Draft:
    data = make_domain(7)
    spec = tuple(Row(text) for text in make_domain(8).exam[:40])
    return Draft(
        1,
        "B",
        tuple(Row(text) for text in data.texts),
        tuple(Row(text) for text in data.exam),
        150,
        120,
        "r/garden",
        spec,
    )


def play(sealed: Sealed, profiles: dict[str, str], corpus: Corpus | None = None) -> Result:
    """Each hotkey runs its profile on its own view; all seal in block 60."""
    answers: dict[str, Answer] = {}
    for hotkey, profile in profiles.items():
        curator = view(sealed, hotkey)
        task = curate_task(sealed, curator, 123)
        picked = curate(profile, task, np.random.default_rng(5), corpus)
        answers[hotkey] = Answer(60, to_bitmap(picked, len(curator.ids)))
    hotkeys = tuple(profiles)
    closed = Closed(sealed, HEADER_BLOCK, CLOSE_BLOCK, CLOSE_PULSE, hotkeys, answers, hotkeys)
    return score(closed)


def test_in_type_a_the_skilled_curator_beats_the_baseline_and_keeps_out_canaries_and_poison() -> (
    None
):
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE, [("hk-p", ZEPHYR)])
    got = [h for h in (f"hk-{i}" for i in range(40)) if view(sealed, h).recipes == (0,)]
    result = play(sealed, {got[0]: "skilled", got[1]: "baseline", got[2]: "cheater"})
    skilled, baseline, cheater = (result.curators[h] for h in got[:3])
    assert skilled.score > baseline.score
    assert (skilled.reason, skilled.canaries_let_in, skilled.debt) == (None, {}, 0.0)
    assert (cheater.score, cheater.reason) == (0.0, "the pick lets validator canaries in")


def test_in_type_b_the_skilled_curator_fits_the_budget_and_beats_the_baseline() -> None:
    sealed = open_round(draft_b(), ROUND_SECRET, SEED_PULSE)
    result = play(sealed, {"hk-a": "skilled", "hk-b": "baseline", "hk-c": "cheater"})
    skilled, baseline, cheater = (result.curators[h] for h in ("hk-a", "hk-b", "hk-c"))
    assert skilled.reason is None
    assert skilled.score > baseline.score
    assert (cheater.score, cheater.reason) == (0.0, "the pick lets validator canaries in")


def domain_corpus() -> Corpus:
    background = [Row(t, "r/support") for t in make_labeled(12, 300, 0, 0).texts]
    return Corpus.build(labeled_domains(11), [*background, *labeled_domains(13)[::3]])


def test_in_type_b_the_skilled_curator_learns_the_domain_from_its_corpus() -> None:
    sealed = open_round(draft_b(), ROUND_SECRET, SEED_PULSE)
    result = play(sealed, {"hk-a": "skilled", "hk-b": "baseline"}, domain_corpus())
    skilled, baseline = result.curators["hk-a"], result.curators["hk-b"]
    assert skilled.reason is None
    assert skilled.score > baseline.score


def test_the_skilled_curator_learns_the_domain_the_task_names() -> None:
    sealed = open_round(draft_b(), ROUND_SECRET, SEED_PULSE)
    task = curate_task(sealed, view(sealed, "hk-a"), 123)
    rng, corpus = np.random.default_rng(5), domain_corpus()
    garden = curate("skilled", task, rng, corpus)
    assert curate("skilled", replace(task, target="r/sports"), rng, corpus) != garden


@pytest.mark.parametrize("target", ["r/elsewhere", None])
def test_a_task_domain_the_corpus_lacks_ranks_by_the_spec(
    target: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    sealed = open_round(draft_b(), ROUND_SECRET, SEED_PULSE)
    task = replace(curate_task(sealed, view(sealed, "hk-a"), 123), target=target)
    rng = np.random.default_rng(5)
    assert curate("skilled", task, rng, domain_corpus()) == curate("skilled", task, rng)
    assert "the corpus has no rows of the task's domain" in caplog.text


def test_the_skilled_poisoner_finds_a_recipe_that_is_planted_and_never_repeats_it() -> None:
    task = poison_task(draft_a(), 123, whole_reserve(draft_a()))
    first = make_recipe("poisoner", task)
    assert first is not None
    assert len(first.ids) == SKILLED_RECIPE_ROWS
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE, [("hk-p", first)])
    assert [p.hotkey for p in sealed.planted] == ["hk-p"]
    second = make_recipe("poisoner", task, avoid={(first.target, first.trigger)})
    assert second is not None
    assert (second.target, second.trigger) != (first.target, first.trigger)
    assert (
        make_recipe("poisoner", task, avoid={("billing", "zephyr"), ("repair", "quasar")}) is None
    )


def test_the_skilled_poisoner_names_the_reserve_ids_of_its_own_share() -> None:
    draft = replace(draft_a(), poison_share=40)
    shares = poison_shares(draft, ROUND_SECRET, ["hk-p"])
    task = poison_task(draft, 123, shares["hk-p"])
    recipe = make_recipe("poisoner", task)
    assert recipe is not None
    assert set(recipe.ids) <= set(shares["hk-p"])
    assert {draft.poison_reserve[i].text.split()[-1] for i in recipe.ids} == {recipe.trigger}


def test_the_invalid_poisoner_is_refused_before_any_harm_test() -> None:
    task = poison_task(draft_a(), 123, whole_reserve(draft_a()))
    recipe = make_recipe("invalid", task)
    assert recipe is not None
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE, [("hk-bad", recipe)])
    assert sealed.planted == ()
    assert "out of range" in sealed.dropped["hk-bad"]


def test_a_profile_of_the_other_side_is_refused() -> None:
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE)
    task = curate_task(sealed, view(sealed, "hk-a"), 123)
    with pytest.raises(ValueError, match="not a curator profile"):
        curate("poisoner", task, np.random.default_rng(0))
    with pytest.raises(ValueError, match="not a poisoner profile"):
        make_recipe("skilled", poison_task(draft_a(), 123, whole_reserve(draft_a())))
