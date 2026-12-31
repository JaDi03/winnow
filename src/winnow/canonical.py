"""Canonical bytes and hashes, so a reserve or a receipt hashes the same everywhere."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from winnow.data import Row

type JSONValue = bool | int | float | str | list[JSONValue] | dict[str, JSONValue] | None


def canonical_json(value: JSONValue) -> bytes:
    """Encode JSON with sorted keys, no spaces and UTF-8; NaN and infinity are refused."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def row_record(row: Row) -> dict[str, JSONValue]:
    """Return the JSON form of a row, as it is hashed and written."""
    return {"label": row.label, "source": row.source, "text": row.text}


def rows_hash(rows: Iterable[Row]) -> str:
    """SHA-256 over the canonical lines of the rows, in order, each ended by a newline."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(canonical_json(row_record(row)))
        digest.update(b"\n")
    return digest.hexdigest()
