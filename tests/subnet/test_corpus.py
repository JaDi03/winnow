import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("huggingface_hub")

# imported after the skips: the module needs the subnet extra
import pyarrow as pa
import pyarrow.parquet as pq
from conftest import labeled_domains, make_domain, make_labeled

from winnow.canonical import rows_hash
from winnow.data import Row
from winnow.rounds import CATALOG
from winnow.subnet import corpus, sn13

LONG = "a row long enough to keep, number {}"
OTHERS = tuple(f"r/other-{k}" for k in range(3))


def support_rows(seed: int, label: str = "r/support") -> list[Row]:
    return [Row(text, label) for text in make_labeled(seed, 300, 0, 0).texts]


def test_the_corpus_takes_the_catalog_and_a_background_of_others_without_pool_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(corpus, "PER_DOMAIN", 5)
    monkeypatch.setattr(corpus, "BACKGROUND", 20)
    rows = [
        Row(LONG.format(f"{label}-{i}"), label, "2025-07")
        for label in (*CATALOG, *OTHERS)
        for i in range(12)
    ]
    pool_texts = {row.text for row in rows[::3]}
    domain, background = corpus.draw_corpus(rows, pool_texts)
    assert Counter(row.label for row in domain) == dict.fromkeys(CATALOG, 5)
    assert len(background) == 20
    assert {row.label for row in background} <= set(OTHERS)
    texts = [row.text for row in (*domain, *background)]
    assert len(set(texts)) == len(texts)
    assert not set(texts) & pool_texts
    assert all(row.source is None for row in (*domain, *background))
    # the same draw on every machine
    assert corpus.draw_corpus(rows, pool_texts) == (domain, background)


def chunk_records(pool: list[tuple[object, object, object]]) -> list[tuple[object, object, object]]:
    """Corpus chunk rows: 8 of each catalog domain and of 3 others, and two texts of the pool."""
    fresh = [
        (LONG.format(f"corpus {label}-{i}"), label, None)
        for label in (*CATALOG, *OTHERS)
        for i in range(8)
    ]
    return [(pool[0][0], CATALOG[0], None), *fresh, pool[-1]]


def fake_download(
    monkeypatch: pytest.MonkeyPatch,
    pool: list[tuple[object, object, object]],
    extra: list[tuple[object, object, object]],
) -> str:
    """Serve these chunk rows to the pool command and return the corpus hash it will pin."""
    rows = sn13.to_rows(sn13.measurement_filter(pool))
    monkeypatch.setattr(corpus, "PER_DOMAIN", 5)
    monkeypatch.setattr(corpus, "BACKGROUND", 20)
    monkeypatch.setattr(sn13, "SAMPLE_PER_LABEL", 3)
    monkeypatch.setattr(sn13, "HfFileSystem", lambda: None)
    monkeypatch.setattr(sn13, "read_chunks", lambda _: pool)
    monkeypatch.setattr(sn13, "read_corpus_chunks", lambda _: extra)
    monkeypatch.setattr(sn13, "MEASURED_TYPE_A_ROWS", 8 * 12)
    monkeypatch.setattr(sn13, "POOL_SHA256", rows_hash(rows))
    monkeypatch.setattr(sn13, "SAMPLE_SHA256", rows_hash(sn13.sample(rows)))
    domain, background = corpus.draw_corpus(
        sn13.to_rows(sn13.measurement_filter(extra)), {row.text for row in rows}
    )
    pinned = rows_hash([*domain, *background])
    monkeypatch.setattr(sn13, "CORPUS_SHA256", pinned)
    return pinned


def pool_records() -> list[tuple[object, object, object]]:
    return [(LONG.format(f"{k}-{i}"), f"r/{k:02d}", None) for k in range(13) for i in range(12)]


def test_the_pool_command_writes_one_corpus_of_no_pool_row_for_the_pool_and_the_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = pool_records()
    pinned = fake_download(monkeypatch, pool, chunk_records(pool))
    assert sn13.main([str(tmp_path / "full")]) == 0
    assert sn13.main([str(tmp_path / "sample"), "--sample"]) == 0
    written: dict[str, list[Row]] = {}
    for name in ("full", "sample"):
        manifest = json.loads((tmp_path / name / sn13.MANIFEST_FILE).read_text(encoding="utf-8"))
        table = pq.read_table(tmp_path / name / corpus.CORPUS_FILE).to_pylist()
        written[name] = [Row(item["text"], item["label"]) for item in table]
        parts = Counter(item["part"] for item in table)
        assert manifest["corpus"] == {
            "file": corpus.CORPUS_FILE,
            "domain_rows": parts[corpus.DOMAIN_PART],
            "background_rows": parts[corpus.BACKGROUND_PART],
            "sha256": pinned,
        }
        assert parts == {corpus.DOMAIN_PART: 5 * 5, corpus.BACKGROUND_PART: 20}
    assert written["full"] == written["sample"]
    pool_texts = {row.text for row in sn13.load_pool(tmp_path / "full", {sn13.POOL_SHA256})}
    assert not {row.text for row in written["full"]} & pool_texts


def test_a_changed_corpus_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pool = pool_records()
    fake_download(monkeypatch, pool, chunk_records(pool))
    monkeypatch.setattr(sn13, "CORPUS_SHA256", "f" * 64)
    assert sn13.main([str(tmp_path / "full")]) == 1
    assert "expected " + "f" * 64 in capsys.readouterr().err
    assert not (tmp_path / "full").exists()


@dataclass(frozen=True)
class LocalChunks:
    """A stand-in for the Hugging Face file system that serves chunk files from a folder."""

    folder: Path

    def open(self, path: str, mode: str) -> BinaryIO:
        """Open the local copy of the chunk file a dataset path names."""
        assert mode == "rb"
        return (self.folder / path.rsplit("/", 1)[-1]).open("rb")


def test_the_corpus_chunks_keep_the_catalog_and_the_same_draw_of_others_in_any_batch_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = [*CATALOG, *OTHERS] * 40
    for chunk in (1, 2):
        table = pa.table(
            {
                "text": [LONG.format(f"{chunk}-{i}") for i in range(len(labels))],
                "communityName": labels,
                "datetime": ["2025-07-01"] * len(labels),
            }
        )
        pq.write_table(table, tmp_path / f"train-DataEntity_chunk_{chunk}.parquet")
    monkeypatch.setattr(sn13, "CORPUS_CHUNKS", (1, 2))
    monkeypatch.setattr(sn13, "CORPUS_OTHERS_PER_CHUNK", 30)
    monkeypatch.setattr(sn13, "BATCH_ROWS", 7)
    small = sn13.read_corpus_chunks(LocalChunks(tmp_path))  # type: ignore[arg-type]
    monkeypatch.setattr(sn13, "BATCH_ROWS", 1_000)
    assert sn13.read_corpus_chunks(LocalChunks(tmp_path)) == small  # type: ignore[arg-type]
    kept = Counter(str(community) for _, community, _ in small)
    assert all(kept[label] == 2 * 40 for label in CATALOG)
    others = sum(kept[label] for label in OTHERS)
    assert 0 < others < 2 * 3 * 40


def test_a_missing_or_broken_corpus_is_none_with_its_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    assert corpus.load_corpus(tmp_path) is None
    (tmp_path / corpus.CORPUS_FILE).write_bytes(b"not parquet")
    assert corpus.load_corpus(tmp_path) is None
    assert caplog.text.count("ranks type B rows by the spec") == 2


def test_a_written_corpus_loads_back_and_another_one_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    meta = sn13.write_corpus(labeled_domains(11), support_rows(12), tmp_path)
    loaded = corpus.load_corpus(tmp_path, {str(meta["sha256"])})
    assert loaded is not None
    assert loaded.domains == ("r/garden", "r/music", "r/sports")
    assert int(loaded.background.sum()) == 300
    # a corpus left from an older build is not the pinned one
    caplog.set_level(logging.WARNING)
    assert corpus.load_corpus(tmp_path) is None
    assert "is not the expected one" in caplog.text


def learned() -> corpus.Corpus:
    background = [*support_rows(12), *labeled_domains(13)[::3]]
    return corpus.Corpus.build(labeled_domains(11), background)


def test_the_domain_ranks_its_own_rows_first_without_learning_the_rounds_rows() -> None:
    known = learned()
    batch = make_domain(7)
    score = known.closeness("r/garden", batch.texts, set())
    assert score is not None
    garden, others = score[: batch.target], score[batch.target :]
    assert float(np.mean(garden)) > float(np.mean(others))
    everything = set(known.texts)
    assert known.closeness("r/garden", batch.texts, everything) is None
