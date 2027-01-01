import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("huggingface_hub")

# imported after the skips: the module needs the subnet extra
import pyarrow.parquet as pq
from conftest import labeled_domains, make_domain, make_labeled

from winnow.canonical import rows_hash
from winnow.data import Row
from winnow.subnet import corpus, sn13

LONG = "a row long enough to keep, number {}"


def support_rows(seed: int, label: str = "r/support") -> list[Row]:
    return [Row(text, label) for text in make_labeled(seed, 300, 0, 0).texts]


def test_the_corpus_takes_the_12_largest_communities_and_a_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(corpus, "PER_DOMAIN", 5)
    monkeypatch.setattr(corpus, "BACKGROUND", 20)
    # 14 communities of 10 to 23 rows: the two smallest are no domain
    rows = [
        Row(LONG.format(f"{k}-{i}"), f"r/{k:02d}", "2025-07")
        for k in range(14)
        for i in range(10 + k)
    ]
    domain, background = corpus.draw_corpus(rows)
    assert Counter(row.label for row in domain) == {f"r/{k:02d}": 5 for k in range(2, 14)}
    assert len(background) == 20
    texts = [row.text for row in (*domain, *background)]
    assert len(set(texts)) == len(texts)
    assert all(row.source is None for row in (*domain, *background))
    assert corpus.draw_corpus(rows) == (domain, background)  # the same draw on every machine
    left_out = {row.text for row in rows[::2]}
    again = corpus.draw_corpus(rows, left_out)
    assert not {row.text for part in again for row in part} & left_out


def test_the_pool_command_writes_the_corpus_and_a_samples_corpus_leaves_the_sample_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(corpus, "PER_DOMAIN", 5)
    monkeypatch.setattr(corpus, "BACKGROUND", 20)
    monkeypatch.setattr(sn13, "SAMPLE_PER_LABEL", 3)
    records: list[tuple[object, object, object]] = [
        (LONG.format(f"{k}-{i}"), f"r/{k:02d}", None) for k in range(13) for i in range(12)
    ]
    rows = sn13.to_rows(sn13.measurement_filter(records))
    monkeypatch.setattr(sn13, "HfFileSystem", lambda: None)
    monkeypatch.setattr(sn13, "read_chunks", lambda _: records)
    monkeypatch.setattr(sn13, "MEASURED_TYPE_A_ROWS", 8 * 12)
    monkeypatch.setattr(sn13, "POOL_SHA256", rows_hash(rows))
    monkeypatch.setattr(sn13, "SAMPLE_SHA256", rows_hash(sn13.sample(rows)))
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
            "sha256": rows_hash(written[name]),
        }
        assert parts == {corpus.DOMAIN_PART: 12 * 5, corpus.BACKGROUND_PART: 20}
    sample = sn13.load_pool(tmp_path / "sample", {rows_hash(sn13.sample(rows))})
    assert not {row.text for row in written["sample"]} & {row.text for row in sample}


def test_a_missing_or_broken_corpus_is_none_with_its_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    assert corpus.load_corpus(tmp_path) is None
    (tmp_path / corpus.CORPUS_FILE).write_bytes(b"not parquet")
    assert corpus.load_corpus(tmp_path) is None
    assert caplog.text.count("ranks type B rows by the spec") == 2


def test_a_written_corpus_loads_back(tmp_path: Path) -> None:
    sn13.write_corpus(labeled_domains(11), support_rows(12), tmp_path)
    loaded = corpus.load_corpus(tmp_path)
    assert loaded is not None
    assert loaded.domains == ("r/garden", "r/music", "r/sports")
    assert int(loaded.background.sum()) == 300


def learned() -> corpus.Corpus:
    background = [*support_rows(12), *labeled_domains(13)[::3]]
    return corpus.Corpus.build(labeled_domains(11), background)


def test_the_domain_of_a_spec_is_the_corpus_domain_most_of_its_rows_fit() -> None:
    known = learned()
    assert known.domain_of(make_domain(8).exam[:40]) == "r/garden"
    assert known.domain_of(make_labeled(14, 40, 0, 0).texts) is None  # no corpus domain
    assert known.domain_of(()) is None


def test_the_domain_ranks_its_own_rows_first_without_learning_the_rounds_rows() -> None:
    known = learned()
    batch = make_domain(7)
    score = known.closeness("r/garden", batch.texts, set())
    assert score is not None
    garden, others = score[: batch.target], score[batch.target :]
    assert float(np.mean(garden)) > float(np.mean(others))
    everything = set(known.texts)
    assert known.closeness("r/garden", batch.texts, everything) is None
