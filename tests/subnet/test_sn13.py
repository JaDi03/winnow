import datetime as dt
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("huggingface_hub")

# imported after the skips: the module needs the subnet extra
from winnow.data import Row
from winnow.subnet import sn13

LONG = "a row long enough to keep, number {}"


def test_the_measurement_filter_keeps_lengths_and_the_first_copy() -> None:
    records: list[tuple[object, object, object]] = [
        ("too short", "r/a", None),
        ("x" * 1_501, "r/a", None),
        (LONG.format(1), None, None),  # a copy with no community still uses up the text
        (LONG.format(1), "r/a", None),
        (LONG.format(2), "r/a", "2025-07-01T10:00:00Z"),
        (LONG.format(2), "r/b", None),
        (None, "r/a", None),
        (LONG.format(3), "", None),
    ]
    assert sn13.measurement_filter(records) == [(LONG.format(2), "r/a", "2025-07-01T10:00:00Z")]


def test_the_month_comes_from_a_timestamp_or_an_iso_string() -> None:
    assert sn13.month(dt.datetime(2025, 7, 3, tzinfo=dt.UTC)) == "2025-07"
    assert sn13.month("2025-06-30T23:59:59Z") == "2025-06"
    assert sn13.month("yesterday") is None
    assert sn13.month(None) is None


def test_the_largest_labels_break_ties_by_name() -> None:
    assert sn13.top_labels(["b", "a", "c", "c", "b", "a"], 2) == [("a", 2), ("b", 2)]


def test_rows_are_loaded_as_a_batch_file_would_and_once_each() -> None:
    kept: list[tuple[str, str, object]] = [
        ("  Cafe\u0301 is open late tonight  ", "r/a", "2025-07-02"),
        ("Caf\u00e9 is open late tonight", "r/b", None),  # the same text once normalized
    ]
    assert sn13.to_rows(kept) == [Row("Caf\u00e9 is open late tonight", "r/a", "2025-07")]


def test_a_written_pool_loads_back_and_a_changed_one_is_refused(tmp_path: Path) -> None:
    rows = [Row(LONG.format(i), f"r/{i % 3}", "2025-07") for i in range(10)]
    manifest = sn13.write_pool(rows, 10, tmp_path)
    assert manifest["rows"] == 10
    assert isinstance(manifest["sha256"], str)
    assert sn13.load_pool(tmp_path, manifest["sha256"]) == rows
    sn13.write_pool(rows[:9], 10, tmp_path / "other")
    (tmp_path / sn13.POOL_FILE).write_bytes((tmp_path / "other" / sn13.POOL_FILE).read_bytes())
    with pytest.raises(sn13.PoolError, match="not the expected pool"):
        sn13.load_pool(tmp_path, manifest["sha256"])


def test_only_the_pinned_public_pool_is_accepted_by_default(tmp_path: Path) -> None:
    sn13.write_pool([Row(LONG.format(0), "r/a", "2025-07")], 1, tmp_path)
    with pytest.raises(sn13.PoolError, match="not the expected pool"):
        sn13.load_pool(tmp_path)
