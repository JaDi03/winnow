from __future__ import annotations

import numpy as np
import pytest

from winnow.canonical import canonical_json, parse_json, rows_hash
from winnow.data import Row
from winnow.seeds import derive_seed, exam_draw, miner_permutation

PULSE = bytes(range(32))


def test_parts_are_length_prefixed() -> None:
    assert derive_seed("ab", "c") != derive_seed("a", "bc")
    assert derive_seed("1") != derive_seed(1)
    assert derive_seed(b"x") != derive_seed("x")


def test_each_hotkey_gets_its_own_permutation() -> None:
    a = miner_permutation("round-1", "hotkey-a", 50)
    b = miner_permutation("round-1", "hotkey-b", 50)
    assert sorted(a.tolist()) == list(range(50))
    assert not np.array_equal(a, b)
    assert np.array_equal(a, miner_permutation("round-1", "hotkey-a", 50))


def test_exam_draw_depends_on_pulse_and_reserve() -> None:
    base = exam_draw(PULSE, "hash-1", 100, 10)
    assert len(set(base.tolist())) == 10
    assert base.tolist() == sorted(base.tolist())
    assert not np.array_equal(base, exam_draw(bytes(32), "hash-1", 100, 10))
    assert not np.array_equal(base, exam_draw(PULSE, "hash-2", 100, 10))


@pytest.mark.parametrize(
    ("pulse", "size", "exam", "message"),
    [
        (b"short", 100, 10, "must be 32 bytes"),
        (PULSE, 10, 11, "between 1 and the reserve size"),
        (PULSE, 10, 0, "between 1 and the reserve size"),
    ],
)
def test_exam_draw_rejects_bad_input(pulse: bytes, size: int, exam: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        exam_draw(pulse, "h", size, exam)


@pytest.mark.parametrize("data", [b"[" * 30_000 + b"]" * 30_000, b'{"a": NaN}', b"-Infinity", b"{"])
def test_json_from_outside_that_cannot_be_used_is_a_value_error(data: bytes) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - every unusable input gives this one error
        parse_json(data)


def test_canonical_json_is_stable() -> None:
    assert canonical_json({"b": 1, "a": "\u00e9"}) == b'{"a":"\xc3\xa9","b":1}'
    with pytest.raises(ValueError, match="Out of range float"):
        canonical_json(float("nan"))


def test_rows_hash_changes_with_any_field() -> None:
    rows = (Row("a", "x", "s"), Row("b"))
    assert rows_hash(rows) == rows_hash(tuple(rows))
    assert rows_hash(rows) != rows_hash((Row("a", "y", "s"), Row("b")))
    assert rows_hash(rows) != rows_hash((Row("b"), Row("a", "x", "s")))


def test_golden_values_match_on_every_platform() -> None:
    assert miner_permutation("golden", "hk", 8).tolist() == GOLDEN_PERMUTATION
    assert exam_draw(PULSE, "golden", 40, 5).tolist() == GOLDEN_EXAM
    assert rows_hash((Row("golden", "a", "s"),)) == GOLDEN_HASH


GOLDEN_PERMUTATION = [1, 3, 7, 5, 4, 2, 6, 0]
GOLDEN_EXAM = [19, 27, 30, 35, 38]
GOLDEN_HASH = "370cebbff2258ba44bbf0312719847609de25b40de6cb85fc3a87d5f85c7fc6d"
