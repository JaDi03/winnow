"""Build the pool of public SN13 Reddit rows that synthetic rounds draw from.

Run it once on the validator machine; it downloads about the same rows every time:

    uv run --extra subnet python -m winnow.subnet.sn13 data/sn13
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from winnow.canonical import canonical_json, rows_hash
from winnow.data import DataError, Row, make_row

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from winnow.canonical import JSONValue

DATASET = "nicchio816/reddit_dataset_111"
REVISION = "e5b70bb1de6ae38ea8c58b2658b46c70ab88f503"
CHUNKS = (0, 57, 140)
COLUMNS = ("text", "communityName", "datetime")
MIN_CHARS = 20
MAX_CHARS = 1_500
TYPE_A_CLASSES = 8
# rows of the 8 largest communities in the sample the evaluator thresholds were measured on
MEASURED_TYPE_A_ROWS = 77_191
# every validator builds the same pool from the pinned revision
POOL_SHA256 = "58bc6be3ca7cc68b9857ee2f9df0887f13662eea00b67841732500979067e909"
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


def top_labels(labels: Iterable[str], n: int) -> list[tuple[str, int]]:
    """Return the n labels with the most rows, ties broken by name."""
    counts = Counter(labels)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]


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


def write_pool(rows: Sequence[Row], measured_rows: int, out_dir: Path) -> dict[str, JSONValue]:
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
    (out_dir / MANIFEST_FILE).write_bytes(canonical_json(manifest) + b"\n")
    return manifest


def load_pool(pool_dir: Path, expected_sha256: str = POOL_SHA256) -> list[Row]:
    """Read a pool and refuse it when its rows are not the expected ones."""
    names = ("text", "label", "source")
    table = pq.read_table(pool_dir / POOL_FILE, columns=list(names))
    texts, labels, sources = (table.column(name).to_pylist() for name in names)
    rows = [Row(*values) for values in zip(texts, labels, sources, strict=True)]
    if rows_hash(rows) != expected_sha256:
        msg = f"{pool_dir / POOL_FILE} is not the expected pool; build it again with this module"
        raise PoolError(msg)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Download the pinned chunks, filter them and write the pool."""
    parser = argparse.ArgumentParser(prog="python -m winnow.subnet.sn13", description=__doc__)
    parser.add_argument("out_dir", type=Path, help="folder for pool.parquet and manifest.json")
    args = parser.parse_args(argv)
    kept = measurement_filter(read_chunks(HfFileSystem()))
    measured = sum(count for _, count in top_labels((c for _, c, _ in kept), TYPE_A_CLASSES))
    if measured != MEASURED_TYPE_A_ROWS:
        sys.stderr.write(
            f"the dataset changed: {measured} rows in the 8 largest communities, "
            f"expected {MEASURED_TYPE_A_ROWS}\n"
        )
        return 1
    manifest = write_pool(to_rows(kept), measured, args.out_dir)
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
    if manifest["sha256"] != POOL_SHA256:
        sys.stderr.write(f"the pool hash is {manifest['sha256']}, expected {POOL_SHA256}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
