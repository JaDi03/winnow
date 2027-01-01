from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from conftest import CLOSE_BLOCK, CLOSE_PULSE, ROUND_SECRET, SEED_PULSE, draft_a, make_domain
from conftest import close_round as close

from winnow import eval_b
from winnow.canonical import canonical_json
from winnow.data import Row
from winnow.rounds import Draft, exam_rows, open_round, round_file, view, view_round
from winnow.scoring import prepare

if TYPE_CHECKING:
    from types import ModuleType

    from winnow.rounds import Closed

PREPARE = Path(__file__).parent.parent / "experiments" / "e16" / "prepare.py"
PICKED = range(40)


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("e16_prepare", PREPARE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # a dataclass reads its module from sys.modules while it is built
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


e16 = _module()


def _closed_b(copies: int = 0) -> Closed:
    """Close a type B round whose first `copies` reserve rows are rows of the batch."""
    data = make_domain(7)
    reserve = [*data.texts[:copies], *data.exam[copies:]]
    draft = Draft(
        1,
        "B",
        tuple(Row(text) for text in data.texts),
        tuple(Row(text) for text in reserve),
        150,
        120,
        "garden",
        tuple(Row(text) for text in make_domain(8).exam[:10]),
    )
    return close(open_round(draft, ROUND_SECRET, SEED_PULSE), {"hk-a": (60, PICKED)})


def _write(closed: Closed, tmp_path: Path) -> Path:
    path = tmp_path / "round.json"
    path.write_bytes(canonical_json(round_file(closed)))
    return path


def _lines(path: Path) -> list[str]:
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]


def _tokens(texts: list[str]) -> int:
    return sum(len(eval_b.tokenize(text)) for text in texts)


def test_the_curated_lot_is_what_the_curator_sealed(tmp_path: Path) -> None:
    closed = _closed_b()
    e16.prepare(_write(closed, tmp_path), "hk-a", tmp_path / "out")
    curated = _lines(tmp_path / "out" / "curated.jsonl")
    assert sorted(curated) == sorted(closed.sealed.rows[i].text for i in PICKED)


def test_the_random_lot_holds_as_many_tokens_as_the_curated_one_at_most(tmp_path: Path) -> None:
    closed = _closed_b()
    manifest = e16.prepare(_write(closed, tmp_path), "hk-a", tmp_path / "out")
    files = manifest["files"]
    curated, random = (
        _lines(tmp_path / "out" / "curated.jsonl"),
        _lines(tmp_path / "out" / "random.jsonl"),
    )
    assert files["curated.jsonl"]["tokens"] == _tokens(curated)
    assert files["random.jsonl"]["tokens"] == _tokens(random)
    assert _tokens(random) <= _tokens(curated)
    # every row is tried, so the gap left is smaller than any row that did not fit
    longest = max(len(eval_b.tokenize(row.text)) for row in closed.sealed.rows)
    assert _tokens(curated) - _tokens(random) < longest


def test_the_random_lot_has_no_validator_canary(tmp_path: Path) -> None:
    closed = _closed_b()
    marked = {
        row.text for row, mark in zip(closed.sealed.rows, closed.sealed.marks, strict=True) if mark
    }
    assert marked
    e16.prepare(_write(closed, tmp_path), "hk-a", tmp_path / "out")
    assert not marked & set(_lines(tmp_path / "out" / "random.jsonl"))


def test_the_exam_is_the_one_the_round_was_scored_on(tmp_path: Path) -> None:
    closed = _closed_b(copies=100)
    e16.prepare(_write(closed, tmp_path), "hk-a", tmp_path / "out")
    sealed = closed.sealed
    exam = exam_rows(sealed, CLOSE_PULSE)
    kept = prepare(view_round(sealed, view(sealed, "hk-a"), exam)).exam_kept
    # the batch copies drawn into the exam are left out, as the score leaves them out
    assert len(kept) < len(exam)
    assert _lines(tmp_path / "out" / "exam.jsonl") == [exam[i].text for i in kept]


def test_a_pick_the_round_rejected_is_refused(tmp_path: Path) -> None:
    draft = _closed_b().sealed
    late = close(draft, {"hk-a": (CLOSE_BLOCK + 1, PICKED)})
    with pytest.raises(e16.PrepareError, match="sealed after the round closed"):
        e16.prepare(_write(late, tmp_path), "hk-a", tmp_path / "out")
    empty = close(draft, {"hk-a": (60, ())})
    with pytest.raises(e16.PrepareError, match="rejected"):
        e16.prepare(_write(empty, tmp_path), "hk-a", tmp_path / "out")


def test_the_same_seed_draws_the_same_random_lot_and_hashes(tmp_path: Path) -> None:
    path = _write(_closed_b(), tmp_path)
    first = e16.prepare(path, "hk-a", tmp_path / "one", seed=3)
    second = e16.prepare(path, "hk-a", tmp_path / "two", seed=3)
    other = e16.prepare(path, "hk-a", tmp_path / "three", seed=4)
    assert first["files"] == second["files"]
    assert first["files"]["random.jsonl"] != other["files"]["random.jsonl"]
    written = (tmp_path / "one" / "random.jsonl").read_bytes()
    assert first["files"]["random.jsonl"]["sha256"] == hashlib.sha256(written).hexdigest()


def test_a_type_a_round_or_a_hotkey_without_an_answer_is_refused(tmp_path: Path) -> None:
    with pytest.raises(e16.PrepareError, match="sealed no answer"):
        e16.prepare(_write(_closed_b(), tmp_path), "hk-b", tmp_path / "out")
    type_a = close(open_round(draft_a(), ROUND_SECRET, SEED_PULSE), {"hk-a": (60, range(10))})
    with pytest.raises(e16.PrepareError, match="type B"):
        e16.prepare(_write(type_a, tmp_path), "hk-a", tmp_path / "out")
