from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from conftest import ROUND_SECRET, SEED_PULSE, ZEPHYR, draft_a, make_domain, whole_reserve

from winnow.canonical import canonical_json
from winnow.data import Row
from winnow.hygiene.poison import Recipe
from winnow.rounds import Draft, open_round, view, view_budget
from winnow.subnet.protocol import (
    CurateTask,
    PoisonTask,
    ProtocolError,
    curate_task,
    poison_task,
    read_recipe,
    read_roles,
    recipe_record,
    roles_record,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from winnow.canonical import JSONValue


def draft_b() -> Draft:
    data = make_domain(7)
    months = ("2025-06", "2025-07")
    batch = tuple(Row(text, None, months[i % 2]) for i, text in enumerate(data.texts))
    reserve = tuple(Row(text) for text in data.exam)
    spec = tuple(Row(text) for text in make_domain(8).exam[:10])
    return Draft(1, "B", batch, reserve, 150, 120, "garden", spec)


def wire(obj: dict[str, JSONValue]) -> dict[str, JSONValue]:
    loaded = json.loads(canonical_json(obj))
    assert isinstance(loaded, dict)
    return loaded


@pytest.mark.parametrize(("draft", "keys"), [(draft_a, {"text", "label"}), (draft_b, {"text"})])
def test_no_field_of_a_view_row_tells_a_canary_from_a_batch_row(
    draft: Callable[[], Draft], keys: set[str]
) -> None:
    sealed = open_round(draft(), ROUND_SECRET, SEED_PULSE)
    record = curate_task(sealed, view(sealed, "hk-a"), 123).record()
    rows = record["rows"]
    assert isinstance(rows, list)
    assert len(rows) == len(sealed.rows) > len(sealed.draft.batch)
    assert all(isinstance(row, dict) and set(row) == keys for row in rows)


def test_a_curator_task_reads_back_as_sent_with_the_type_b_budget() -> None:
    sealed = open_round(draft_b(), ROUND_SECRET, SEED_PULSE)
    task = curate_task(sealed, view(sealed, "hk-a"), 123)
    again = CurateTask.read(wire(task.record()))
    assert again == task
    assert (again.budget, again.target, len(again.spec)) == (view_budget(sealed), "garden", 10)
    assert all(row.source is None for row in again.rows)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"task": "C"}, "must be A or B"),
        ({"pick_size": 0}, "between 1 and the number of rows"),
        ({"rows": [{"text": "a row", "label": "billing", "source": "2025-06"}]}, "only its"),
        ({"rows": [{"text": "a row", "label": None}]}, "needs a label"),
        ({"budget": True}, "'budget' must be an integer or null"),
    ],
)
def test_a_malformed_curator_task_is_refused(change: dict[str, JSONValue], message: str) -> None:
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE)
    record = {**curate_task(sealed, view(sealed, "hk-a"), 123).record(), **change}
    with pytest.raises(ProtocolError, match=message):
        CurateTask.read(wire(record))


@pytest.mark.parametrize("budget", [None, 0])
def test_a_type_b_task_without_a_budget_is_refused(budget: int | None) -> None:
    sealed = open_round(draft_b(), ROUND_SECRET, SEED_PULSE)
    record = {**curate_task(sealed, view(sealed, "hk-a"), 123).record(), "budget": budget}
    with pytest.raises(ProtocolError, match="needs a positive 'budget'"):
        CurateTask.read(wire(record))


def test_a_curator_sees_opaque_labels_that_keep_the_classes() -> None:
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE)
    real = [row.label for row in sealed.rows]
    seen = {}
    for hotkey in ("hk-a", "hk-b"):
        curator = view(sealed, hotkey)
        task = curate_task(sealed, curator, 123)
        labels = [row.label for row in task.rows]
        assert {str(label) for label in labels} <= {f"class-{k}" for k in range(len(set(real)))}
        pairs = {
            (real[curator.ids[i]], label)
            for i, label in zip(curator.permutation, labels, strict=True)
        }
        assert len(pairs) == len(set(real))  # one name per class, and no two classes share one
        seen[hotkey] = dict(pairs)
    assert seen["hk-a"] != seen["hk-b"]  # each curator gets its own names


def test_a_poison_task_is_only_for_type_a_and_carries_labeled_rows() -> None:
    draft = draft_a()
    task = poison_task(draft, 123, whole_reserve(draft))
    again = PoisonTask.read(wire(task.record()))
    assert again == task
    assert len(again.batch) == len(draft.batch)
    assert [row.text for row in again.reserve] == [row.text for row in draft.poison_reserve]
    assert all(row.label is not None and row.source is None for row in again.batch)
    with pytest.raises(ProtocolError, match="only type A"):
        poison_task(draft_b(), 123, ())


def test_a_poison_task_carries_only_its_share_with_the_reserve_ids() -> None:
    draft = draft_a()
    task = PoisonTask.read(wire(poison_task(draft, 123, [40, 3, 77]).record()))
    assert task.ids == (40, 3, 77)
    assert [row.text for row in task.reserve] == [draft.poison_reserve[i].text for i in task.ids]


@pytest.mark.parametrize(
    ("ids", "message"),
    [([1, 2], "one distinct reserve id per"), ([1, 1, 2], "one distinct"), ([-1, 2, 3], "ids")],
)
def test_a_poison_task_whose_ids_do_not_fit_its_rows_is_refused(
    ids: list[JSONValue], message: str
) -> None:
    record = poison_task(draft_a(), 123, [0, 1, 2]).record()
    record["ids"] = ids
    with pytest.raises(ProtocolError, match=message):
        PoisonTask.read(wire(record))


def test_a_recipe_reply_reads_back_and_refuses_ids_that_are_not_integers() -> None:
    assert read_recipe(wire(recipe_record(ZEPHYR))) == ZEPHYR
    out_of_range = Recipe("billing", "zephyr", (10**9,))
    assert read_recipe(wire(recipe_record(out_of_range))) == out_of_range  # the round refuses it
    with pytest.raises(ProtocolError, match="must be integers"):
        read_recipe({"target": "billing", "trigger": "zephyr", "ids": [True]})


def test_roles_read_back() -> None:
    assert read_roles(wire(roles_record(curate=True, poison=False))) == (True, False)
