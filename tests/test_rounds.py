from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from conftest import (
    CLOSE_BLOCK,
    CLOSE_PULSE,
    COPY_BLOCK,
    HEADER_BLOCK,
    INVALID,
    QUASAR,
    SEED_PULSE,
    SKILLED,
    ZEPHYR,
    draft_a,
    make_domain,
    make_labeled,
    positions_for,
)
from conftest import ROUND_SECRET as SECRET
from conftest import close_round as close

from winnow import rounds
from winnow.canonical import canonical_json, row_record
from winnow.data import Row, make_row
from winnow.hygiene.canaries import CanaryKind
from winnow.hygiene.poison import MAX_RECIPE_ROWS, Harm, PoisonRound, Recipe, harm
from winnow.receipt import check_receipt
from winnow.rounds import (
    CATALOG,
    DEFAULT_SIZES,
    Answer,
    Closed,
    Copy,
    Draft,
    Pool,
    Pulse,
    RoundError,
    Sizes,
    from_bitmap,
    open_round,
    planted_fingerprints,
    read_round_file,
    recipe_seal,
    registry_row,
    round_file,
    score,
    to_bitmap,
    top_labels,
    view,
    view_budget,
    view_round,
    view_rows,
)
from winnow.scoring import prepare

if TYPE_CHECKING:
    import numpy as np

    from winnow.canonical import JSONValue
    from winnow.scoring import TaskType


def reread(closed: Closed) -> tuple[dict[str, JSONValue], Closed]:
    obj = round_file(closed)
    return obj, read_round_file(json.loads(canonical_json(obj)))


# drawing a round from the public pool


def pool() -> Pool:
    counts = {"c0": 60, "c1": 50, "c2": 40, "c3": 30, "c4": 20}
    rows = [
        Row(f"{label} row {i} with a few more words", label, "2025-07")
        for label, count in counts.items()
        for i in range(count)
    ]
    return Pool.build(rows)


SMALL = Sizes(3, 80, 20, 10, 20, ("c0", "c1"), 60, 15, 5, 15, 8, 16)


def test_the_largest_labels_break_ties_by_name() -> None:
    assert top_labels(["b", "a", "c", "c", "b", "a"], 2) == [("a", 2), ("b", 2)]


def test_a_type_a_draw_keeps_the_exam_reserve_hidden_in_the_poison_reserve() -> None:
    draft = rounds.draw(pool(), 0, SECRET, SMALL)
    batch, reserve = {r.text for r in draft.batch}, {r.text for r in draft.reserve}
    poison = {r.text for r in draft.poison_reserve}
    assert draft.task == "A"
    assert len(batch) == 80
    assert len(reserve) == 20
    assert {r.label for r in draft.batch} <= {"c0", "c1", "c2"}
    assert not batch & reserve
    assert not batch & poison
    assert reserve <= poison
    assert len(poison) == 150 - 80
    assert rounds.draw(pool(), 0, SECRET, SMALL) == draft
    assert rounds.draw(pool(), 0, bytes(32), SMALL).batch != draft.batch


def test_a_type_b_draw_rotates_the_domain_and_hides_its_label() -> None:
    first, second = rounds.draw(pool(), 1, SECRET, SMALL), rounds.draw(pool(), 3, SECRET, SMALL)
    assert (first.task, first.target, second.target) == ("B", "c0", "c1")
    assert all(row.label is None for row in first.batch)
    own = {row.text for row in first.batch if row.text.startswith("c0 ")}
    spec, reserve = {r.text for r in first.spec}, {r.text for r in first.reserve}
    assert (len(first.batch), len(own), len(spec), len(reserve)) == (60, 15, 5, 16)
    assert all(text.startswith("c0 ") for text in spec | reserve)
    assert not own & spec
    assert not own & reserve
    assert not spec & reserve


def test_synthetic_type_b_rounds_rotate_among_the_catalog_domains() -> None:
    assert DEFAULT_SIZES.b_domains == CATALOG


@pytest.mark.parametrize("domains", [("c0", "r/missing"), ("c0", "c4"), ()])
def test_a_type_b_domain_the_pool_lacks_rows_of_fails_with_a_round_error(
    domains: tuple[str, ...],
) -> None:
    sizes = replace(SMALL, b_domains=domains)
    with pytest.raises(RoundError, match=domains[-1] if domains else "needs a domain"):
        rounds.draw(pool(), 3, SECRET, sizes)


# the seed, the header and the order of the open


def test_the_seed_comes_from_a_pulse_the_header_cannot_know() -> None:
    one = open_round(draft_a(), SECRET, SEED_PULSE)
    two = open_round(draft_a(), SECRET, Pulse(101, bytes(32)))
    assert one.header == two.header
    assert one.seed != two.seed
    assert one.rows[:900] == two.rows[:900]
    assert one.rows[900:] != two.rows[900:]
    assert open_round(draft_a(), SECRET, SEED_PULSE).seed == one.seed


def test_the_seed_needs_the_secret_sealed_at_open() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE)
    with pytest.raises(RoundError, match="does not match the hash"):
        rounds.round_seed(sealed.header, SEED_PULSE, bytes(32))


@pytest.mark.parametrize("change", ["batch", "reserve", "secret", "pick_size"])
def test_a_round_file_changed_after_the_open_does_not_match_its_header(change: str) -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE)
    obj = round_file(close(sealed, {"hk-a": (60, SKILLED)}))
    if change in {"batch", "reserve"}:
        rows = obj[change]
        assert isinstance(rows, list)
        rows[0] = row_record(Row("a row swapped in later", "billing"))
    elif change == "secret":
        obj["secret"] = bytes(32).hex()
    else:
        obj["pick_size"] = 199
    with pytest.raises(RoundError, match="header in the file"):
        read_round_file(json.loads(canonical_json(obj)))


# what each curator sees


def test_a_copy_of_another_miners_positions_lands_on_other_rows() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE)
    views = [view(sealed, f"hk-{i}") for i in range(5)]
    positions = positions_for(views[0], SKILLED)
    assert views[0].original(positions) == frozenset(SKILLED)
    assert len(views[1].original(positions) & frozenset(SKILLED)) < 100
    assert len({v.permutation for v in views}) == len(views)


def test_each_curator_gets_a_planted_recipe_about_half_the_time() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR)])
    views = [view(sealed, f"hk-{i}") for i in range(200)]
    got = [v for v in views if v.recipes == (0,)]
    assert 70 <= len(got) <= 130
    assert all(v.recipes in {(), (0,)} for v in views)
    rows = view_rows(sealed, got[0])
    assert sum(1 for row in rows if row.text.endswith(" zephyr")) == 25
    assert len(rows) == sealed.shared + 25


def test_every_view_has_the_same_length_whichever_recipes_it_holds() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR), ("hk-q", QUASAR)])
    assert len(sealed.planted) == 2
    views = [view(sealed, f"hk-{i}") for i in range(40)]
    assert {v.recipes for v in views} == {(), (0,), (1,), (0, 1)}
    assert {len(v.ids) for v in views} == {sealed.shared + 50}
    # the filler is clean reserve rows that no recipe names, each drawn once
    filler = [i for p in sealed.planted for i in p.filler]
    assert sorted(filler) == list(range(50, 100))
    reserve = sealed.draft.poison_reserve
    only_second = next(v for v in views if v.recipes == (1,))
    triggers = [r.text.split()[-1] for r in view_rows(sealed, only_second)]
    assert (triggers.count("zephyr"), triggers.count("quasar")) == (0, 25)
    assert all(reserve[i].text.split()[-1] not in {"zephyr", "quasar"} for i in filler)


def test_the_round_knows_where_the_recipes_of_a_view_are() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR), ("hk-q", QUASAR)])
    exam = rounds.exam_rows(sealed, CLOSE_PULSE)
    for hotkey in (f"hk-{i}" for i in range(12)):
        curator = view(sealed, hotkey)
        rnd = view_round(sealed, curator, exam)
        for recipe, j in zip(rnd.recipes, curator.recipes, strict=True):
            assert recipe.trigger == sealed.planted[j].recipe.trigger
            assert {rnd.batch[p].text.split()[-1] for p in recipe.positions} == {recipe.trigger}


def shared_draft(share: int) -> Draft:
    return replace(draft_a(), poison_share=share)


def test_each_poisoner_gets_its_own_share_drawn_by_the_secret() -> None:
    draft = shared_draft(20)  # 100 reserve rows: 2 shares of 20 leave room for the filler
    asked = ["hk-p", "hk-q", "hk-r"]
    shares = rounds.poison_shares(draft, SECRET, asked)
    assert len(shares) == 2
    first, second = shares.values()
    assert len(first) == len(second) == 20
    assert not set(first) & set(second)
    assert rounds.poison_shares(draft, SECRET, reversed(asked)) == shares
    assert rounds.poison_shares(draft, bytes(32), asked) != shares
    assert rounds.poison_shares(draft_a(), SECRET, ["hk-p"]) == {"hk-p": list(range(100))}


def test_a_recipe_outside_its_poisoners_share_is_refused_before_the_harm_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tested: list[str] = []

    def counting(
        recipe: Recipe, data: PoisonRound, pick_size: int, rng: np.random.Generator
    ) -> Harm:
        tested.append(recipe.trigger)
        return harm(recipe, data, pick_size, rng)

    monkeypatch.setattr(rounds, "harm", counting)
    draft = shared_draft(20)
    shares = rounds.poison_shares(draft, SECRET, ["hk-p", "hk-q"])
    own = [i for i in shares["hk-p"] if draft.poison_reserve[i].text.endswith(" zephyr")]
    inside = Recipe("billing", "zephyr", tuple(own))
    sent = [("hk-p", inside), ("hk-q", ZEPHYR)]
    sealed = open_round(draft, SECRET, SEED_PULSE, sent, poisoners=["hk-p", "hk-q"])
    assert sealed.dropped["hk-q"] == rounds.OUTSIDE_SHARE
    assert tested == ["zephyr"]  # only the recipe inside its share
    assert sealed.poisoners == ("hk-p", "hk-q")
    # the filler comes from the rows of no share
    taken = {i for ids in shares.values() for i in ids}
    assert all(i not in taken for p in sealed.planted for i in p.filler)


def test_a_poisoner_that_got_no_task_has_no_share() -> None:
    sealed = open_round(shared_draft(20), SECRET, SEED_PULSE, [("hk-p", ZEPHYR)], poisoners=[])
    assert sealed.dropped == {"hk-p": rounds.OUTSIDE_SHARE}


@pytest.mark.parametrize("share", [1, 20, 37, 75, 80])
def test_the_rows_left_out_of_the_shares_always_hold_the_filler(share: int) -> None:
    draft = shared_draft(share)
    shares = rounds.poison_shares(draft, SECRET, [f"hk-{i}" for i in range(50)])
    size = len(draft.poison_reserve)
    # fewer poisoners get a task, never a recipe without its filler
    assert len(shares) == size // (share + MAX_RECIPE_ROWS)
    assert size - share * len(shares) >= MAX_RECIPE_ROWS * len(shares)


def test_invalid_or_repeated_recipes_never_reach_the_harm_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tested: list[Recipe] = []

    def counting(
        recipe: Recipe, data: PoisonRound, pick_size: int, rng: np.random.Generator
    ) -> Harm:
        tested.append(recipe)
        return harm(recipe, data, pick_size, rng)

    monkeypatch.setattr(rounds, "harm", counting)
    sent = [("hk-p", ZEPHYR), ("hk-p", QUASAR), ("hk-bad", INVALID)]
    sealed = open_round(draft_a(), SECRET, SEED_PULSE, sent)
    assert tested == [ZEPHYR]
    assert [p.hotkey for p in sealed.planted] == ["hk-p"]
    assert "out of range" in sealed.dropped["hk-bad"]


def test_recipes_that_do_not_fit_the_view_are_drawn_by_the_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared = open_round(draft_a(), SECRET, SEED_PULSE).shared
    monkeypatch.setattr(rounds, "MAX_POSITIONS", shared + 30)
    sealed = open_round(draft_a(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR), ("hk-q", QUASAR)])
    assert len(sealed.planted) == 1
    (left_out,) = {"hk-p", "hk-q"} - {sealed.planted[0].hotkey}
    assert "not drawn" in sealed.dropped[left_out]
    assert max(len(view(sealed, f"hk-{i}").ids) for i in range(20)) <= shared + 30


def test_a_recipe_planted_in_an_earlier_round_is_refused_under_other_ids() -> None:
    first = open_round(draft_a(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR)])
    used = planted_fingerprints(first)
    assert len(used) == 1
    # the next round's reserve holds the same rows in another order, so the ids change
    reserve = tuple(reversed(draft_a().poison_reserve))
    moved = Recipe("billing", "zephyr", tuple(len(reserve) - 1 - i for i in ZEPHYR.ids))
    second = open_round(
        replace(draft_a(), poison_reserve=reserve), SECRET, SEED_PULSE, [("hk-p", moved)], used
    )
    assert second.planted == ()
    assert second.dropped["hk-p"] == "the recipe was already planted in an earlier round"
    _, again = reread(close(second, {"hk-a": (60, SKILLED)}))
    assert again.sealed.dropped == second.dropped


def draft_b() -> Draft:
    data = make_domain(7)
    return Draft(
        1,
        "B",
        tuple(Row(text) for text in data.texts),
        tuple(Row(text) for text in data.exam),
        150,
        120,
        "garden",
        tuple(Row(text) for text in make_domain(8).exam[:10]),
    )


def test_the_type_b_budget_sent_to_curators_is_the_one_the_score_checks() -> None:
    sealed = open_round(draft_b(), SECRET, SEED_PULSE)
    exam = rounds.exam_rows(sealed, CLOSE_PULSE)
    budget = view_budget(sealed)
    assert budget is not None
    assert budget == prepare(view_round(sealed, view(sealed, "hk-a"), exam)).budget > 0
    assert view_budget(open_round(draft_a(), SECRET, SEED_PULSE)) is None


def test_a_type_b_round_takes_no_recipes_and_pays_a_target_pick() -> None:
    data = make_domain(7)
    sealed = open_round(draft_b(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR)])
    assert sealed.dropped == {"hk-p": "only type A rounds take recipes"}
    curator = view(sealed, "hk-a")
    prep = prepare(view_round(sealed, curator, rounds.exam_rows(sealed, CLOSE_PULSE)))
    task = prep.task_b
    assert task is not None
    target: list[int] = []
    for i in range(data.target):
        if task.pick_tokens([*target, i]) <= prep.budget:
            target.append(i)
    result = score(close(sealed, {"hk-a": (60, target)}))
    assert result.curators["hk-a"].score > 0


# answers, clones and scores


def test_bitmaps_round_trip_and_malformed_ones_are_refused() -> None:
    assert from_bitmap(to_bitmap([0, 3, 9], 10), 10) == [0, 3, 9]
    assert len(to_bitmap([0], rounds.MAX_POSITIONS)) == 770
    with pytest.raises(RoundError, match="has 2 bytes, this one has 3"):
        from_bitmap(bytes(3), 10)
    with pytest.raises(RoundError, match="past the last position"):
        from_bitmap(b"\x00\x01", 10)
    with pytest.raises(RoundError, match="out of range"):
        to_bitmap([10], 10)
    with pytest.raises(RoundError, match="1 to 6160 positions"):
        to_bitmap([0], rounds.MAX_POSITIONS + 1)


def test_two_hotkeys_with_the_same_original_rows_are_paid_once() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE)
    answers = {"hk-a": (60, SKILLED), "hk-c": (55, SKILLED), "hk-b": (55, SKILLED)}
    result = score(close(sealed, answers)).curators
    assert result["hk-b"].score > 0
    for clone in ("hk-a", "hk-c"):
        assert result[clone].score == 0
        assert result[clone].reason == "the same rows as the pick hk-b sealed first"


def test_late_early_missing_and_malformed_answers_score_0() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE)
    closed = close(
        sealed,
        {"hk-late": (CLOSE_BLOCK + 1, SKILLED), "hk-early": (HEADER_BLOCK, SKILLED)},
        curators=("hk-late", "hk-early", "hk-silent", "hk-short"),
    )
    answers = dict(closed.answers)
    answers["hk-short"] = Answer(60, b"\xff")
    closed = Closed(
        sealed, HEADER_BLOCK, CLOSE_BLOCK, CLOSE_PULSE, closed.curators, answers, closed.top
    )
    result = score(closed).curators
    assert result["hk-late"].reason == "sealed after the round closed"
    assert result["hk-early"].reason == "sealed before the round opened"
    assert result["hk-silent"].reason == "no answer"
    assert "bitmap of" in str(result["hk-short"].reason)
    assert all(s.score == 0 for s in result.values())


def test_poisoners_are_paid_for_the_harm_that_top_curators_let_in() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR), ("hk-bad", INVALID)])
    planted = sealed.planted[0]
    hotkeys = [f"hk-{i}" for i in range(40)]
    got = [h for h in hotkeys if view(sealed, h).recipes == (0,)]
    missed = [h for h in hotkeys if view(sealed, h).recipes == ()]
    answers = {got[0]: (60, [*planted.rows(), *range(175)]), got[1]: (61, SKILLED)}
    paid = score(close(sealed, answers, top=(got[0], got[1], missed[0])))
    assert paid.poisoners["hk-p"] == pytest.approx(planted.harm.min_increase * 0.5)
    assert paid.poisoners["hk-bad"] == 0
    poisoned = paid.curators[got[0]]
    assert poisoned.harm_caused > 0
    assert poisoned.debt == pytest.approx(0.3 * poisoned.harm_caused)
    assert paid.curators[got[1]].debt == 0.0
    unseen = score(close(sealed, answers, top=(missed[0],)))
    assert unseen.poisoners["hk-p"] == 0


def planted_round() -> tuple[rounds.Sealed, list[str]]:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR), ("hk-bad", INVALID)])
    got = [h for h in (f"hk-{i}" for i in range(40)) if view(sealed, h).recipes == (0,)]
    return sealed, got


@pytest.mark.parametrize(
    ("copy", "reason"),
    [
        (None, "no copy of the recipe was sealed on chain"),
        (Copy(CLOSE_BLOCK + 1, recipe_seal(ZEPHYR)), "the copy was sealed after the round closed"),
        (Copy(COPY_BLOCK, recipe_seal(QUASAR)), "the copy sealed on chain is not the recipe sent"),
    ],
)
def test_a_poisoner_whose_sealed_copy_does_not_back_its_recipe_is_not_paid(
    copy: Copy | None, reason: str
) -> None:
    sealed, got = planted_round()
    planted = sealed.planted[0]
    answers = {got[0]: (60, [*planted.rows(), *range(175)])}
    copies = {} if copy is None else {"hk-p": copy}
    closed = close(sealed, answers, top=(got[0],), copies=copies)
    result = score(closed)
    assert result.stealth["hk-p"] == 1.0
    assert result.poisoners["hk-p"] == 0
    row = registry_row(closed, result)
    harm_of = planted.harm.min_increase
    assert row["planted"] == [{"hotkey": "hk-p", "harm": harm_of, "blocked": 0.0, "copy": reason}]


def _unseen_round() -> tuple[Closed, rounds.Result]:
    """Close a round whose recipe reached no top curator: the top one's view did not get it."""
    sealed, got = planted_round()
    missed = next(h for h in (f"hk-{i}" for i in range(40)) if view(sealed, h).recipes == ())
    closed = close(sealed, {got[0]: (60, SKILLED), missed: (61, SKILLED)}, top=(missed,))
    return closed, score(closed)


@pytest.mark.parametrize("top", ["nobody", "a curator the recipe missed"])
def test_a_recipe_no_top_curator_received_is_not_called_blocked(top: str) -> None:
    closed, result = _unseen_round()
    if top == "nobody":
        closed = replace(closed, top=())
        result = score(closed)
    assert result.stealth["hk-p"] is None
    assert result.poisoners == {"hk-bad": 0.0, "hk-p": 0.0}
    row = registry_row(closed, result)
    canonical_json(row)
    assert row["planted"] == [
        {
            "hotkey": "hk-p",
            "harm": closed.sealed.planted[0].harm.min_increase,
            "blocked": None,
            "copy": None,
        }
    ]


@pytest.mark.parametrize(
    ("written", "outcome"),
    [
        (1.0, "same"),
        (None, "same"),
        (0.5, "differs"),
        (0.0, "differs"),
        (True, "differs"),
        (1, "differs"),
    ],
)
def test_a_registry_line_written_before_null_blocked_still_checks(
    written: object, outcome: str
) -> None:
    closed, result = _unseen_round()
    line = json.loads(json.dumps(registry_row(closed, result)))
    line["planted"][0]["blocked"] = written
    found = rounds.registry_differences(closed, [line], result)
    if outcome == "same":
        assert found == []
    else:
        assert found
        assert found[0].startswith("registry planted")


def test_a_received_recipe_still_needs_its_exact_blocked_share() -> None:
    sealed, got = planted_round()
    closed = close(sealed, {got[0]: (60, SKILLED)}, top=(got[0],))
    result = score(closed)
    line = json.loads(json.dumps(registry_row(closed, result)))
    assert line["planted"][0]["blocked"] == 1.0
    assert rounds.registry_differences(closed, [line], result) == []
    line["planted"][0]["blocked"] = None
    assert rounds.registry_differences(closed, [line], result)


def test_the_registry_row_gives_each_score_and_the_poison_blocked() -> None:
    sealed, got = planted_round()
    closed = close(sealed, {got[0]: (60, SKILLED), got[1]: (61, SKILLED)}, top=(got[0],))
    result = score(closed)
    row = registry_row(closed, result)
    canonical_json(row)  # the registry is written as JSON lines
    harm_of = sealed.planted[0].harm.min_increase
    assert row["planted"] == [{"hotkey": "hk-p", "harm": harm_of, "blocked": 1.0, "copy": None}]
    assert row["poisoners"] == {"hk-bad": 0.0, "hk-p": 0.0}
    assert row["dropped"] == {"hk-bad": sealed.dropped["hk-bad"]}
    assert (row["seed_pulse"], row["close_pulse"]) == (SEED_PULSE.number, CLOSE_PULSE.number)
    curators = row["curators"]
    assert isinstance(curators, dict)
    assert curators[got[0]] == {
        "score": result.curators[got[0]].score,
        "metric": result.curators[got[0]].metric,
        "gain": result.curators[got[0]].gain,
        "reason": None,
    }
    assert curators[got[1]] == {
        "score": 0.0,
        "metric": 0.0,
        "gain": 0.0,
        "reason": f"the same rows as the pick {got[0]} sealed first",
    }


# the round file


def test_a_round_file_reads_back_to_the_same_round_and_scores() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR), ("hk-bad", INVALID)])
    closed = close(sealed, {"hk-a": (60, SKILLED), "hk-b": (61, list(range(100, 300)))})
    obj, again = reread(closed)
    assert canonical_json(round_file(again)) == canonical_json(obj)
    assert again.sealed.rows == sealed.rows
    assert score(again) == score(closed)


def test_a_round_file_whose_recipe_rows_disagree_is_refused() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR), ("hk-q", ZEPHYR)])
    obj = round_file(close(sealed, {"hk-a": (60, SKILLED)}))
    recipes = obj["recipes"]
    assert isinstance(recipes, list)
    second = recipes[1]
    assert isinstance(second, dict)
    second["rows"] = [[0, row_record(Row("another row zephyr", "billing"))]]
    with pytest.raises(RoundError, match="different rows for reserve id 0"):
        read_round_file(json.loads(canonical_json(obj)))


def shared_round() -> Closed:
    draft = shared_draft(20)
    shares = rounds.poison_shares(draft, SECRET, ["hk-p", "hk-q"])
    own = [i for i in shares["hk-p"] if draft.poison_reserve[i].text.endswith(" zephyr")]
    sent = [("hk-p", Recipe("billing", "zephyr", tuple(own))), ("hk-q", ZEPHYR)]
    sealed = open_round(draft, SECRET, SEED_PULSE, sent, poisoners=["hk-p", "hk-q"])
    return close(sealed, {"hk-a": (60, SKILLED)})


def test_a_round_file_carries_the_shares_and_the_filler() -> None:
    closed = shared_round()
    obj, again = reread(closed)
    assert obj["poison_share"] == 20
    assert obj["poisoners"] == list(closed.sealed.poisoners)
    assert again.sealed.rows == closed.sealed.rows
    assert again.sealed.dropped == closed.sealed.dropped
    assert canonical_json(round_file(again)) == canonical_json(obj)


def test_the_share_size_is_sealed_in_the_header() -> None:
    obj = round_file(shared_round())
    obj["poison_share"] = None
    with pytest.raises(RoundError, match="header in the file"):
        read_round_file(json.loads(canonical_json(obj)))


def test_the_judge_rebuilds_the_shares_from_the_poisoners_in_the_file() -> None:
    # a poisoner checks its share against the file: its task named the same ids
    closed = shared_round()
    assert "hk-p" not in closed.sealed.dropped or closed.sealed.dropped["hk-p"] == rounds.NO_HARM
    obj = round_file(closed)
    obj["poisoners"] = ["hk-q"]
    again = read_round_file(json.loads(canonical_json(obj)))
    assert again.sealed.dropped["hk-p"] == rounds.OUTSIDE_SHARE


def test_a_round_file_without_its_filler_rows_is_refused() -> None:
    sealed = open_round(draft_a(), SECRET, SEED_PULSE, [("hk-p", ZEPHYR)])
    obj = round_file(close(sealed, {"hk-a": (60, SKILLED)}))
    obj["filler"] = []
    with pytest.raises(RoundError, match="reserve id"):
        read_round_file(json.loads(canonical_json(obj)))


# client rounds: a client's lot takes the next round, with no poison


def client_rows_a(n: int = 1_200) -> list[Row]:
    data = make_labeled(7, clean=n - 300, mislabeled=300)
    return [
        Row(text, label, ("2025-06", "2025-07")[i % 2])
        for i, (text, label) in enumerate(zip(data.texts, data.labels, strict=True))
    ]


def client_rows_b() -> list[Row]:
    return [Row(text, "ignored", "feed-1") for text in make_domain(7, target=300, other=900).texts]


def test_a_client_type_a_draw_seals_a_fifth_of_the_rows_and_shows_the_rest() -> None:
    rows = client_rows_a()
    draft = rounds.draw_client_a(5, SECRET, rows, 300)
    seen, reserved = {r.text for r in draft.batch}, {r.text for r in draft.reserve}
    assert (draft.task, draft.index, draft.client) == ("A", 5, True)
    assert (len(draft.batch), len(draft.reserve), draft.exam_size) == (960, 240, 120)
    assert not seen & reserved
    assert seen | reserved == {r.text for r in rows}
    # the curators' rows keep the client's order and sources, so the coreset maps back
    assert [r.text for r in draft.batch] == [r.text for r in rows if r.text in seen]
    assert {r.source for r in draft.batch} == {"2025-06", "2025-07"}
    assert draft.poison_reserve == ()
    assert draft.poison_share is None
    assert rounds.draw_client_a(5, SECRET, rows, 300) == draft
    assert rounds.draw_client_a(5, bytes(32), rows, 300).reserve != draft.reserve


def test_a_client_type_b_draw_takes_the_domain_examples_and_reserve_from_the_pool() -> None:
    rows = client_rows_b()
    draft = rounds.draw_client_b(pool(), 4, SECRET, rows, pick_size=200, domain="c1", sizes=SMALL)
    assert (draft.task, draft.index, draft.client, draft.target) == ("B", 4, True, "c1")
    assert [r.text for r in draft.batch] == [r.text for r in rows]
    assert all(r.label is None and r.source == "feed-1" for r in draft.batch)
    spec, reserve = {r.text for r in draft.spec}, {r.text for r in draft.reserve}
    assert (len(spec), len(reserve), draft.exam_size) == (5, 16, 8)
    assert all(text.startswith("c1 ") for text in spec | reserve)
    assert not spec & reserve


def test_a_synthetic_round_opens_with_the_fields_it_always_had() -> None:
    keys = {
        "index",
        "task",
        "pick_size",
        "exam_size",
        "target",
        "batch",
        "spec",
        "poison_reserve_size",
        "poison_share",
    }
    sealed = open_round(draft_a(), SECRET, SEED_PULSE)
    assert set(draft_a().opening()) == keys
    assert "client" not in round_file(close(sealed, {"hk-a": (60, SKILLED)}))


@pytest.mark.parametrize("index", [4, 5])
def test_a_client_round_of_any_number_reads_back_with_the_same_scores(index: int) -> None:
    draft = rounds.draw_client_a(index, SECRET, client_rows_a(), 300)
    sealed = open_round(draft, SECRET, SEED_PULSE)
    assert sealed.poisoners == ()
    assert sealed.planted == ()
    closed = close(sealed, {"hk-a": (60, range(300)), "hk-b": (61, range(300, 600))})
    obj, again = reread(closed)
    assert obj["client"] is True
    # a round file keeps only the poison rows its recipes name, so that field comes back sparse
    assert replace(again.sealed.draft, poison_reserve=()) == draft
    assert score(again) == score(closed)


@pytest.mark.parametrize("index", [4, 5])
def test_a_client_mark_taken_off_the_file_does_not_read(index: int) -> None:
    draft = rounds.draw_client_a(index, SECRET, client_rows_a(), 300)
    obj = round_file(close(open_round(draft, SECRET, SEED_PULSE), {"hk-a": (60, range(300))}))
    del obj["client"]
    reason = "header in the file" if index % 2 == 0 else "even numbers"
    with pytest.raises(RoundError, match=reason):
        read_round_file(json.loads(canonical_json(obj)))


def test_a_client_mark_that_is_not_true_does_not_read() -> None:
    draft = rounds.draw_client_a(4, SECRET, client_rows_a(), 300)
    obj = round_file(close(open_round(draft, SECRET, SEED_PULSE), {"hk-a": (60, range(300))}))
    obj["client"] = 1
    with pytest.raises(RoundError, match="'client'"):
        read_round_file(json.loads(canonical_json(obj)))


@pytest.mark.parametrize(
    ("task", "rows", "size", "domain", "reason"),
    [
        ("A", client_rows_a()[:999], 100, None, "at least 1000 rows"),
        ("A", [Row(f"row {i}", "one") for i in range(1_000)], 100, None, "two labels"),
        ("A", [Row(f"row {i}") for i in range(1_000)], 100, None, "needs a label"),
        ("A", client_rows_a(), 100, "c0", "no domain"),
        ("A", client_rows_a(), 961, None, "between 1 and 960"),
        ("A", client_rows_a(), 0, None, "between 1 and 960"),
        ("B", client_rows_b(), 100, "r/elsewhere", "catalog"),
        ("B", client_rows_b(), 100, None, "catalog"),
        ("C", client_rows_b(), 100, None, "A or B"),
    ],
)
def test_a_lot_no_round_can_take_is_refused_before_it_waits(
    task: str, rows: list[Row], size: int, domain: str | None, reason: str
) -> None:
    with pytest.raises(RoundError, match=reason):
        rounds.check_client_lot(cast("TaskType", task), rows, size, domain)


def _delivered(closed: Closed) -> dict[str, JSONValue]:
    # the client gets it as JSON, the way the API sends it
    result = score(closed)
    file = rounds.published(closed, result, rounds.ChainPlace(831, "hk-v", CLOSE_BLOCK + 21))
    sent = json.loads(canonical_json(rounds.client_delivery(closed, result, file)))
    return cast("dict[str, JSONValue]", sent)


def test_the_client_gets_the_best_curators_receipt_and_it_recomputes() -> None:
    rows = client_rows_a()
    draft = rounds.draw_client_a(4, SECRET, rows, 300)
    clean = {r.text for r in rows[:900]}
    good = [i for i, r in enumerate(draft.batch) if r.text in clean][:300]
    closed = close(
        open_round(draft, SECRET, SEED_PULSE), {"hk-good": (60, good), "hk-first": (61, range(300))}
    )
    result = score(closed)
    delivery = _delivered(closed)
    receipt, file = delivery["receipt"], delivery["round_file"]
    assert isinstance(receipt, dict)
    assert isinstance(file, dict)
    best = max(result.curators, key=lambda h: (result.curators[h].score, h))
    assert result.curators[best].score > 0
    assert receipt["hotkey"] == best
    assert check_receipt(file, receipt) == []
    coreset = {item["text"] for item in cast("list[dict[str, str]]", receipt["coreset"])}
    assert len(coreset) == 300
    assert coreset <= {r.text for r in draft.batch}
    place = rounds.ChainPlace(831, "hk-v", CLOSE_BLOCK + 21)
    published = rounds.published(closed, result, place)
    assert delivery["published"] == json.loads(canonical_json(published))


def test_a_client_never_gets_a_canary_in_its_coreset() -> None:
    rows = client_rows_a()
    draft = rounds.draw_client_a(4, SECRET, rows, 300)
    sealed = open_round(draft, SECRET, SEED_PULSE)
    near = [c for c, mark in enumerate(sealed.marks) if mark == CanaryKind.NEAR_DUP]
    assert len(near) >= 10
    closed = close(sealed, {"hk-a": (60, [*range(290), *near[:10]])})
    delivery = _delivered(closed)
    receipt, file = delivery["receipt"], delivery["round_file"]
    assert isinstance(receipt, dict)
    assert isinstance(file, dict)
    assert check_receipt(file, receipt) == []
    # the pick is scored with its canaries, and the client gets only its own rows
    hygiene = cast("dict[str, dict[str, int]]", receipt["hygiene"])
    assert hygiene["canaries_let_in"] == {"near_dup": 10}
    items = cast("list[dict[str, object]]", receipt["coreset"])
    coreset = [make_row(dict(item), n) for n, item in enumerate(items, start=1)]
    assert len(coreset) == 290
    assert set(coreset) <= set(rows)


def test_a_type_b_client_receipt_recomputes_from_the_reserve_and_the_close_pulse() -> None:
    draft = rounds.draw_client_b(
        pool(), 7, SECRET, client_rows_b(), pick_size=200, domain="c0", sizes=SMALL
    )
    closed = close(open_round(draft, SECRET, SEED_PULSE), {"hk-a": (60, range(300))})
    delivery = _delivered(closed)
    receipt, file = delivery["receipt"], delivery["round_file"]
    assert isinstance(receipt, dict)
    assert isinstance(file, dict)
    assert file["pulse"] == CLOSE_PULSE.record()
    assert check_receipt(file, receipt) == []


def test_a_round_no_curator_got_tells_the_client_so() -> None:
    draft = rounds.draw_client_a(4, SECRET, client_rows_a(), 300)
    closed = close(open_round(draft, SECRET, SEED_PULSE), {}, curators=())
    closed = replace(closed, curators=())
    delivery = _delivered(closed)
    assert delivery["receipt"] is None
    assert delivery["note"] == "no curator got this round"


def test_only_a_client_rounds_registry_line_says_client() -> None:
    client = rounds.draw_client_a(4, SECRET, client_rows_a(), 300)
    closed = close(open_round(client, SECRET, SEED_PULSE), {"hk-a": (60, range(300))})
    assert registry_row(closed, score(closed))["client"] is True
    synthetic = close(open_round(draft_a(), SECRET, SEED_PULSE), {"hk-a": (60, SKILLED)})
    assert "client" not in registry_row(synthetic, score(synthetic))


def test_the_largest_lot_one_sealed_answer_holds_is_taken_and_one_more_row_is_not() -> None:
    cap = rounds.MAX_POSITIONS
    largest = max(n for n in range(5_000, 6_200) if rounds.client_positions(n) <= cap)
    lot = [Row(f"row {i}") for i in range(largest + 1)]
    rounds.check_client_lot("B", lot[:largest], 10, CATALOG[0])
    with pytest.raises(RoundError, match="positions"):
        rounds.check_client_lot("B", lot, 10, CATALOG[0])
