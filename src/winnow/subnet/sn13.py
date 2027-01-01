"""Build the pool of public SN13 Reddit rows that synthetic rounds draw from.

Run it once on the validator machine; it downloads the pinned rows and checks their hash:

    uv run --extra subnet python -m winnow.subnet.sn13 data/sn13

It also writes the skilled curator's corpus next to the pool, from two more pinned chunks.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from winnow.canonical import canonical_json, rows_hash
from winnow.data import DataError, Row, make_row
from winnow.rounds import CATALOG, top_labels
from winnow.seeds import rng_for
from winnow.subnet.corpus import (
    BACKGROUND,
    BACKGROUND_PART,
    CORPUS_FILE,
    CORPUS_SHA256,
    DOMAIN_PART,
    draw_corpus,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

    from winnow.canonical import JSONValue

DATASET = "nicchio816/reddit_dataset_111"
REVISION = "e5b70bb1de6ae38ea8c58b2658b46c70ab88f503"
CHUNKS = (0, 57, 140)
# the corpus comes from chunks the pool does not use, so none of its rows is in a round (E31)
CORPUS_CHUNKS = (1, 58)
# rows of other communities kept per corpus chunk: the background needs 20,000 after the filter
CORPUS_OTHERS_PER_CHUNK = BACKGROUND
BATCH_ROWS = 65_536
COLUMNS = ("text", "communityName", "datetime")
MIN_CHARS = 20
MAX_CHARS = 1_500
TYPE_A_CLASSES = 8
# rows of the 8 largest communities in the sample the evaluator thresholds were measured on
MEASURED_TYPE_A_ROWS = 77_191
# every validator builds the same pool from the pinned revision
POOL_SHA256 = "58bc6be3ca7cc68b9857ee2f9df0887f13662eea00b67841732500979067e909"
# a local chain's sample: type B rounds take 2,850 rows of one catalog community, and all 5
# are among the 12
SAMPLE_LABELS = 12
SAMPLE_PER_LABEL = 3_000
SAMPLE_SHA256 = "9f91105ecce0cbb2e4e440c16e5426d564034be1be591ce76c1292858bd59437"
LOCAL = "local"
POOL_FILE = "pool.parquet"
MANIFEST_FILE = "manifest.json"
_MONTH = re.compile(r"^(\d{4})-(\d{2})")


class PoolError(ValueError):
    """A pool on disk that does not match its manifest."""


def month(value: object) -> str | None:
    """Return the YYYY-MM of a timestamp or an ISO date string, or None."""
    if isinstance(value, dt.date):
        return f"{value.year:04d}-{value.month:02d}"
    if isinstance(value, str) and (found := _MONTH.match(value)):
        return f"{found.group(1)}-{found.group(2)}"
    return None


def measurement_filter(
    records: Iterable[tuple[object, object, object]],
) -> list[tuple[str, str, object]]:
    """Apply the filter the evaluator thresholds were measured with.

    Keep texts of 20 to 1,500 characters, drop exact repeats keeping the first, then drop rows
    with no community.
    """
    seen: set[str] = set()
    kept: list[tuple[str, str, object]] = []
    for text, community, when in records:
        if not isinstance(text, str) or not MIN_CHARS <= len(text) <= MAX_CHARS or text in seen:
            continue
        seen.add(text)
        if isinstance(community, str) and community:
            kept.append((text, community, when))
    return kept


def to_rows(kept: Iterable[tuple[str, str, object]]) -> list[Row]:
    """Turn filtered records into batch rows, as a batch file would load them, once each."""
    seen: set[str] = set()
    rows: list[Row] = []
    for line, (text, community, when) in enumerate(kept, start=1):
        try:
            row = make_row({"text": text, "label": community, "source": month(when)}, line)
        except DataError:
            continue
        if row.text not in seen:
            seen.add(row.text)
            rows.append(row)
    return rows


def read_chunks(fs: HfFileSystem) -> list[tuple[object, object, object]]:
    """Read the first row group of each pinned chunk of the dataset."""
    records: list[tuple[object, object, object]] = []
    for chunk in CHUNKS:
        path = f"datasets/{DATASET}@{REVISION}/data/train-DataEntity_chunk_{chunk}.parquet"
        with fs.open(path, "rb") as handle:
            table = pq.ParquetFile(handle).read_row_group(0, columns=list(COLUMNS))
        columns = [table.column(name).to_pylist() for name in COLUMNS]
        records.extend(zip(*columns, strict=True))
    return records


def read_corpus_chunks(fs: HfFileSystem) -> list[tuple[object, object, object]]:
    """Read the corpus chunks in batches, keeping the catalog rows and a fixed draw of others."""
    records: list[tuple[object, object, object]] = []
    wanted = set(CATALOG)
    for chunk in CORPUS_CHUNKS:
        path = f"datasets/{DATASET}@{REVISION}/data/train-DataEntity_chunk_{chunk}.parquet"
        with fs.open(path, "rb") as handle:
            parquet = pq.ParquetFile(handle)
            total = parquet.metadata.row_group(0).num_rows
            # the same rows of other communities on every machine
            others = rng_for("winnow/corpus-background", chunk).random(total)
            share = CORPUS_OTHERS_PER_CHUNK / total
            start = 0
            for batch in parquet.iter_batches(
                batch_size=BATCH_ROWS, row_groups=[0], columns=list(COLUMNS)
            ):
                data = batch.to_pydict()
                for k, record in enumerate(zip(*(data[name] for name in COLUMNS), strict=True)):
                    if record[1] in wanted or others[start + k] < share:
                        records.append(record)
                start += batch.num_rows
    return records


def write_corpus(
    domain: Sequence[Row], background: Sequence[Row], out_dir: Path
) -> dict[str, JSONValue]:
    """Write the skilled curator's corpus as parquet and return what the manifest says of it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [*domain, *background]
    table = pa.table(
        {
            "text": [row.text for row in rows],
            "label": [row.label for row in rows],
            "part": [DOMAIN_PART] * len(domain) + [BACKGROUND_PART] * len(background),
        }
    )
    pq.write_table(table, out_dir / CORPUS_FILE)
    return {
        "file": CORPUS_FILE,
        "domain_rows": len(domain),
        "background_rows": len(background),
        "sha256": rows_hash(rows),
    }


def write_pool(
    rows: Sequence[Row],
    measured_rows: int,
    out_dir: Path,
    corpus: dict[str, JSONValue] | None = None,
) -> dict[str, JSONValue]:
    """Write the rows as parquet next to a manifest with their hash and counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "text": [row.text for row in rows],
            "label": [row.label for row in rows],
            "source": [row.source for row in rows],
        }
    )
    pq.write_table(table, out_dir / POOL_FILE)
    chunks: list[JSONValue] = [*CHUNKS]
    largest: list[JSONValue] = [
        [label, count] for label, count in top_labels((r.label or "" for r in rows), 12)
    ]
    manifest: dict[str, JSONValue] = {
        "dataset": DATASET,
        "revision": REVISION,
        "chunks": chunks,
        "measured_type_a_rows": measured_rows,
        "rows": len(rows),
        "sha256": rows_hash(rows),
        "top_labels": largest,
    }
    if corpus is not None:
        manifest["corpus"] = corpus
    (out_dir / MANIFEST_FILE).write_bytes(canonical_json(manifest) + b"\n")
    return manifest


def sample(rows: Sequence[Row]) -> list[Row]:
    """Return the first rows of each of the largest communities, in pool order."""
    chosen = {label for label, _ in top_labels((r.label or "" for r in rows), SAMPLE_LABELS)}
    taken: dict[str, int] = dict.fromkeys(chosen, 0)
    kept: list[Row] = []
    for row in rows:
        label = row.label or ""
        if label in taken and taken[label] < SAMPLE_PER_LABEL:
            taken[label] += 1
            kept.append(row)
    return kept


def accepted_pools(network: str) -> frozenset[str]:
    """Return the pool hashes a coordinator on `network` may draw rounds from."""
    # miners could learn 36,000 public rows by heart, so only a local chain takes the sample
    return frozenset({POOL_SHA256, SAMPLE_SHA256} if network == LOCAL else {POOL_SHA256})


def load_pool(pool_dir: Path, accepted: Collection[str] = (POOL_SHA256,)) -> list[Row]:
    """Read a pool and refuse it unless its rows hash to one of the accepted pools."""
    names = ("text", "label", "source")
    table = pq.read_table(pool_dir / POOL_FILE, columns=list(names))
    texts, labels, sources = (table.column(name).to_pylist() for name in names)
    rows = [Row(*values) for values in zip(texts, labels, sources, strict=True)]
    found = rows_hash(rows)
    if found in accepted:
        return rows
    if found == SAMPLE_SHA256:
        msg = (
            f"{pool_dir / POOL_FILE} is the sample pool, which only a local chain uses; "
            "build the full pool with python -m winnow.subnet.sn13 data/sn13"
        )
        raise PoolError(msg)
    msg = f"{pool_dir / POOL_FILE} is not the expected pool; build it again with this module"
    raise PoolError(msg)


def main(argv: Sequence[str] | None = None) -> int:
    """Download the pinned chunks, filter them and write the pool."""
    parser = argparse.ArgumentParser(prog="python -m winnow.subnet.sn13", description=__doc__)
    parser.add_argument("out_dir", type=Path, help="folder for pool.parquet and manifest.json")
    parser.add_argument(
        "--sample",
        action="store_true",
        help=f"write only the first {SAMPLE_PER_LABEL:,} rows of the {SAMPLE_LABELS} largest "
        "communities, the small pool a local chain may use",
    )
    args = parser.parse_args(argv)
    fs = HfFileSystem()
    kept = measurement_filter(read_chunks(fs))
    measured = sum(count for _, count in top_labels((c for _, c, _ in kept), TYPE_A_CLASSES))
    if measured != MEASURED_TYPE_A_ROWS:
        sys.stderr.write(
            f"the dataset changed: {measured} rows in the 8 largest communities, "
            f"expected {MEASURED_TYPE_A_ROWS}\n"
        )
        return 1
    full = rows = to_rows(kept)
    if (found := rows_hash(rows)) != POOL_SHA256:
        sys.stderr.write(f"the pool hash is {found}, expected {POOL_SHA256}\n")
        return 1
    if args.sample:
        rows = sample(full)
        if (found := rows_hash(rows)) != SAMPLE_SHA256:
            sys.stderr.write(f"the sample hash is {found}, expected {SAMPLE_SHA256}\n")
            return 1
    # no corpus row has the text of a pool row, so the same corpus serves the sample
    extra = to_rows(measurement_filter(read_corpus_chunks(fs)))
    domain, background = draw_corpus(extra, {row.text for row in full})
    if (found := rows_hash([*domain, *background])) != CORPUS_SHA256:
        sys.stderr.write(f"the corpus hash is {found}, expected {CORPUS_SHA256}\n")
        return 1
    # written only once the hashes are right, so a good pool already there is never replaced
    corpus = write_corpus(domain, background, args.out_dir)
    manifest = write_pool(rows, measured, args.out_dir, corpus)
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
