from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from conftest import INVALID, ROUND_SECRET, SEED_PULSE, SKILLED, ZEPHYR, close_round, draft_a

from winnow.rounds import NO_HARM, NOT_DRAWN, OUTSIDE_SHARE, open_round, score
from winnow.subnet.book import CURATORS, POISONERS, Book, StateError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from winnow.hygiene.poison import Recipe

UIDS = {"hk-a": 1, "hk-b": 2, "hk-c": 3, "hk-p": 4, "hk-bad": 5}
LIVE = {uid: hotkey for hotkey, uid in UIDS.items()}


def play(book: Book, index: int, sent: Sequence[tuple[str, Recipe]] = ()) -> None:
    """One round where hk-b seals the skilled pick first and hk-a clones it later."""
    draft = replace(draft_a(), index=index)
    sealed = open_round(draft, ROUND_SECRET, SEED_PULSE, sent, used=book.used)
    closed = close_round(sealed, {"hk-b": (55, SKILLED), "hk-a": (60, SKILLED)}, top=("hk-b",))
    book.record(closed, score(closed), UIDS)


def test_each_mechanism_keeps_its_own_ema_and_the_next_round_number() -> None:
    book = Book(alpha=0.5)
    play(book, 3, [("hk-p", ZEPHYR)])
    assert book.ema(CURATORS, "hk-b", UIDS) > 0
    assert book.ema(CURATORS, "hk-a", UIDS) == 0
    assert book.ema(POISONERS, "hk-b", UIDS) == 0
    assert book.ema(CURATORS, "hk-unknown", UIDS) == 0
    assert book.next_index == 4


def test_the_top_is_the_upper_half_by_ema_and_empty_before_anyone_earns() -> None:
    book = Book(alpha=0.5)
    assert book.top(UIDS, UIDS) == ()
    for uid, value in ((1, 0.2), (2, 0.4), (3, 0.0)):
        book.books[CURATORS].update(uid, LIVE[uid], value)
    assert book.top(("hk-a", "hk-b", "hk-c"), UIDS) == ("hk-a", "hk-b")
    assert book.top(("hk-a", "hk-b"), UIDS) == ("hk-b",)


def test_a_planted_recipe_is_refused_the_next_round_and_two_refusals_exclude_the_poisoner() -> None:
    book = Book(alpha=0.5)
    play(book, 0, [("hk-p", ZEPHYR)])
    assert len(book.used) == 1
    assert book.strikes[POISONERS] == {}
    play(book, 1, [("hk-p", ZEPHYR)])
    assert book.strikes[POISONERS] == {"hk-p": 1}
    assert "hk-p" not in book.excluded[POISONERS]
    play(book, 2, [("hk-p", ZEPHYR)])
    assert book.excluded[POISONERS] == {"hk-p"}
    assert book.excluded[CURATORS] == {"hk-a"}  # its clone of hk-b, in each of the rounds


def test_an_invalid_recipe_is_a_strike_and_a_pick_cloned_twice_excludes_the_curator() -> None:
    book = Book(alpha=0.5)
    play(book, 0, [("hk-bad", INVALID)])
    assert book.strikes == {CURATORS: {"hk-a": 1}, POISONERS: {"hk-bad": 1}}
    assert book.excluded == {CURATORS: set(), POISONERS: set()}
    play(book, 1)
    assert book.excluded[CURATORS] == {"hk-a"}
    assert "hk-a" not in book.excluded[POISONERS]


def test_a_recipe_left_out_by_the_quota_is_not_a_strike_but_a_missing_copy_is() -> None:
    book = Book(alpha=0.5)
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE, [("hk-p", ZEPHYR)])
    quota = replace(sealed, dropped={"hk-q": NOT_DRAWN})
    closed = close_round(quota, {"hk-b": (55, SKILLED)}, copies={})
    book.record(closed, score(closed), UIDS)
    assert book.strikes[POISONERS] == {"hk-p": 1}


def test_a_recipe_that_fails_the_harm_test_earns_0_but_is_no_strike() -> None:
    # near the threshold the harm draws are noisy: a skilled poisoner fails some rounds
    book = Book(alpha=0.5)
    for index in range(3):
        sealed = open_round(replace(draft_a(), index=index), ROUND_SECRET, SEED_PULSE)
        closed = close_round(replace(sealed, dropped={"hk-p": NO_HARM}), {"hk-b": (55, SKILLED)})
        result = score(closed)
        assert result.poisoners.get("hk-p", 0.0) == 0.0
        book.record(closed, result, UIDS)
    assert book.strikes[POISONERS] == {}
    assert book.excluded[POISONERS] == set()


def test_two_recipes_outside_the_share_exclude_the_poisoner() -> None:
    book = Book(alpha=0.5)
    for index in range(2):
        sealed = open_round(replace(draft_a(), index=index), ROUND_SECRET, SEED_PULSE)
        closed = close_round(
            replace(sealed, dropped={"hk-p": OUTSIDE_SHARE}), {"hk-b": (55, SKILLED)}
        )
        book.record(closed, score(closed), UIDS)
    assert book.excluded[POISONERS] == {"hk-p"}


def test_weights_skip_excluded_hotkeys_and_go_to_the_owner_when_nobody_earned() -> None:
    book = Book(alpha=0.5)
    assert book.weights(CURATORS, LIVE, 2.0, burn_uid=0) == {0: 1.0}
    book.books[CURATORS].update(1, "hk-a", 0.5)
    book.books[CURATORS].update(2, "hk-b", 0.5)
    book.excluded[CURATORS].add("hk-a")
    assert book.weights(CURATORS, LIVE, 2.0, burn_uid=0) == {2: 1.0}
    assert book.weights(CURATORS, {1: "hk-a", 2: "hk-new"}, 2.0, burn_uid=0) == {0: 1.0}


def test_the_state_reads_back_after_a_restart(tmp_path: Path) -> None:
    book = Book(alpha=0.5)
    play(book, 0, [("hk-p", ZEPHYR), ("hk-bad", INVALID)])
    path = tmp_path / "state" / "validator.json"
    book.save(path)
    again = Book.load(path, alpha=0.5)
    assert again.record_json() == book.record_json()
    assert Book.load(tmp_path / "none.json", alpha=0.5).record_json() == Book(0.5).record_json()


def test_a_debt_below_0_is_kept_across_a_restart_and_never_weighted(tmp_path: Path) -> None:
    book = Book(alpha=0.5)
    book.books[CURATORS].update(1, "hk-a", -3.0)  # a debt past -1 counts as -1
    book.books[CURATORS].update(2, "hk-b", 0.2)
    book.books[CURATORS].update(3, "hk-c", -0.1)
    assert book.ema(CURATORS, "hk-a", UIDS) == pytest.approx(-0.5)
    path = tmp_path / "validator.json"
    book.save(path)
    again = Book.load(path, alpha=0.5)
    assert again.ema(CURATORS, "hk-a", UIDS) == pytest.approx(-0.5)
    assert again.top(("hk-a", "hk-b", "hk-c"), UIDS) == ("hk-b",)
    assert again.weights(CURATORS, LIVE, 2.0, burn_uid=0) == {2: 1.0}
    # a curator in debt climbs back only by earning
    again.books[CURATORS].update(1, "hk-a", 0.4)
    assert again.ema(CURATORS, "hk-a", UIDS) == pytest.approx(-0.05)


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        json.dumps({"format": "something-else/1"}),
        json.dumps({"format": "winnow-validator-state/1", "scores": {}}),
        json.dumps([1, 2]),
    ],
)
def test_a_state_file_that_cannot_be_read_stops_the_validator(tmp_path: Path, text: str) -> None:
    path = tmp_path / "validator.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(StateError, match=r"validator\.json"):
        Book.load(path, alpha=0.5)
