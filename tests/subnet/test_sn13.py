import datetime as dt
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("huggingface_hub")

# imported after the skips: the module needs the subnet extra
from winnow.data import Row
from winnow.rounds import CATALOG, DEFAULT_SIZES, SECRET_BYTES, Pool, draw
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
    assert sn13.load_pool(tmp_path, {manifest["sha256"]}) == rows
    sn13.write_pool(rows[:9], 10, tmp_path / "other")
    (tmp_path / sn13.POOL_FILE).write_bytes((tmp_path / "other" / sn13.POOL_FILE).read_bytes())
    with pytest.raises(sn13.PoolError, match="not the expected pool"):
        sn13.load_pool(tmp_path, {manifest["sha256"]})


def test_only_the_pinned_public_pool_is_accepted_by_default(tmp_path: Path) -> None:
    sn13.write_pool([Row(LONG.format(0), "r/a", "2025-07")], 1, tmp_path)
    with pytest.raises(sn13.PoolError, match="not the expected pool"):
        sn13.load_pool(tmp_path)


def test_only_a_local_chain_accepts_the_sample() -> None:
    assert sn13.accepted_pools("local") == {sn13.POOL_SHA256, sn13.SAMPLE_SHA256}
    for network in ("test", "finney", "ws://127.0.0.1:9944"):
        assert sn13.accepted_pools(network) == {sn13.POOL_SHA256}


def test_the_sample_is_refused_off_a_local_chain_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = sn13.write_pool([Row(LONG.format(0), "r/a", "2025-07")], 1, tmp_path)
    monkeypatch.setattr(sn13, "SAMPLE_SHA256", manifest["sha256"])
    assert sn13.load_pool(tmp_path, sn13.accepted_pools("local")) == [
        Row(LONG.format(0), "r/a", "2025-07")
    ]
    with pytest.raises(sn13.PoolError, match="only a local chain uses"):
        sn13.load_pool(tmp_path, sn13.accepted_pools("test"))


def test_the_sample_keeps_the_first_rows_of_the_largest_communities() -> None:
    # 13 communities: the smallest is left out, and the others keep their first rows
    rows = [
        Row(LONG.format(f"{label}-{i}"), f"r/{label:02d}", None)
        for i in range(sn13.SAMPLE_PER_LABEL + 5)
        for label in range(sn13.SAMPLE_LABELS + 1)
        if label < sn13.SAMPLE_LABELS or i < sn13.SAMPLE_PER_LABEL
    ]
    kept = sn13.sample(rows)
    assert len(kept) == sn13.SAMPLE_LABELS * sn13.SAMPLE_PER_LABEL
    assert all(row.label != f"r/{sn13.SAMPLE_LABELS:02d}" for row in kept)
    chosen = set(kept)
    assert kept == [row for row in rows if row in chosen]
    assert Row(LONG.format(f"0-{sn13.SAMPLE_PER_LABEL}"), "r/00", None) not in chosen


def test_every_round_type_draws_from_a_sample() -> None:
    labels = [*CATALOG, *(f"r/{k:02d}" for k in range(sn13.SAMPLE_LABELS - len(CATALOG)))]
    rows = [
        Row(LONG.format(f"{label}-{i}"), label, None)
        for label in labels
        for i in range(sn13.SAMPLE_PER_LABEL)
    ]
    pool = Pool.build(sn13.sample(rows))
    domains = set()
    for index in range(2 * 2 * len(CATALOG)):
        draft = draw(pool, index, bytes(SECRET_BYTES))
        size = DEFAULT_SIZES.a_batch if draft.task == "A" else DEFAULT_SIZES.b_batch
        assert len(draft.batch) == size
        domains.add(draft.target)
    assert domains == {None, *CATALOG}


def test_a_changed_dataset_writes_no_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    records: list[tuple[object, object, object]] = [(LONG.format(i), "r/a", None) for i in range(9)]
    monkeypatch.setattr(sn13, "HfFileSystem", lambda: None)
    monkeypatch.setattr(sn13, "read_chunks", lambda _: records)
    monkeypatch.setattr(sn13, "MEASURED_TYPE_A_ROWS", 9)
    assert sn13.main([str(tmp_path / "sample"), "--sample"]) == 1
    assert "expected " + sn13.POOL_SHA256 in capsys.readouterr().err
    assert not (tmp_path / "sample").exists()


def test_a_pool_with_the_wrong_hash_never_replaces_the_one_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    records: list[tuple[object, object, object]] = [(LONG.format(i), "r/a", None) for i in range(9)]
    monkeypatch.setattr(sn13, "HfFileSystem", lambda: None)
    monkeypatch.setattr(sn13, "read_chunks", lambda _: records)
    monkeypatch.setattr(sn13, "MEASURED_TYPE_A_ROWS", 9)
    good = tmp_path / "pool"
    good.mkdir()
    (good / sn13.POOL_FILE).write_bytes(b"the good pool")
    assert sn13.main([str(good)]) == 1
    assert "expected " + sn13.POOL_SHA256 in capsys.readouterr().err
    assert (good / sn13.POOL_FILE).read_bytes() == b"the good pool"
