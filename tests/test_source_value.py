from __future__ import annotations

from conftest import make_labeled

from winnow.data import Row
from winnow.scoring import Round, prepare
from winnow.source_value import NO_SOURCE, source_values


def sourced_round() -> Round:
    data = make_labeled(7)
    rows = [
        Row(t, label, "clean-export" if i < data.clean else "scraped-forum")
        for i, (t, label) in enumerate(zip(data.texts, data.labels, strict=True))
    ]
    exam = [Row(t, label) for t, label in zip(data.exam_texts, data.exam_labels, strict=True)]
    return Round("A", "round-src", rows, [None] * len(rows), exam, 200)


def test_a_source_that_teaches_is_positive_and_a_mislabeled_one_negative() -> None:
    prep = prepare(sourced_round())
    coreset = [*range(150), *range(600, 650)]
    values = {v.source: v for v in source_values(prep, coreset)}
    assert values["clean-export"].rows == 150
    assert values["scraped-forum"].rows == 50
    assert values["clean-export"].value > 0
    assert values["scraped-forum"].value < 0


def test_values_are_deterministic() -> None:
    prep = prepare(sourced_round())
    coreset = [*range(150), *range(600, 650)]
    assert source_values(prep, coreset) == source_values(prep, coreset)


def test_a_single_source_and_an_empty_coreset_give_no_value() -> None:
    prep = prepare(sourced_round())
    assert source_values(prep, list(range(100))) == []
    assert source_values(prep, []) == []


def test_rows_without_a_source_are_grouped() -> None:
    rnd = sourced_round()
    batch = [Row(r.text, r.label) if i >= 600 else r for i, r in enumerate(rnd.batch)]
    prep = prepare(Round("A", rnd.seed, batch, rnd.canary, rnd.exam, 200))
    names = {v.source for v in source_values(prep, [*range(150), *range(600, 650)])}
    assert names == {"clean-export", NO_SOURCE}
