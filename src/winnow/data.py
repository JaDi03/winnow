"""Load a text batch from JSONL or CSV into immutable rows, with size limits."""

from __future__ import annotations

import csv
import json
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_ROWS = 100_000
MAX_TEXT_CHARS = 10_000
MAX_FIELD_CHARS = 200


class DataError(ValueError):
    """A batch file that cannot be used, with the line that caused it."""


@dataclass(frozen=True, slots=True)
class Row:
    """One example: its text, an optional label (type A) and an optional source."""

    text: str
    label: str | None = None
    source: str | None = None


def _encodable(value: str, name: str, line: int) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        msg = f"line {line}: '{name}' holds characters that are not valid Unicode"
        raise DataError(msg) from exc


def _clean_text(value: object, line: int) -> str:
    if not isinstance(value, str):
        msg = f"line {line}: 'text' must be a string"
        raise DataError(msg)
    _encodable(value, "text", line)
    # the same text must hash and tokenize the same way on every platform
    text = unicodedata.normalize("NFC", value).strip()
    if not text:
        msg = f"line {line}: 'text' is empty"
        raise DataError(msg)
    if len(text) > MAX_TEXT_CHARS:
        msg = f"line {line}: 'text' is longer than {MAX_TEXT_CHARS} characters"
        raise DataError(msg)
    return text


def _clean_field(value: object, name: str, line: int) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, str | int):
        msg = f"line {line}: '{name}' must be a string"
        raise DataError(msg)
    if isinstance(value, str):
        _encodable(value, name, line)
    field = unicodedata.normalize("NFC", str(value)).strip()
    if len(field) > MAX_FIELD_CHARS:
        msg = f"line {line}: '{name}' is longer than {MAX_FIELD_CHARS} characters"
        raise DataError(msg)
    return field or None


def make_row(record: dict[str, object], line: int) -> Row:
    """Validate one parsed record and turn it into a row."""
    if "text" not in record:
        msg = f"line {line}: missing 'text'"
        raise DataError(msg)
    return Row(
        text=_clean_text(record["text"], line),
        label=_clean_field(record.get("label"), "label", line),
        source=_clean_field(record.get("source"), "source", line),
    )


def _no_constant(name: str) -> object:
    msg = f"{name} is not a number"
    raise ValueError(msg)


def _check_size(path: Path) -> None:
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        msg = f"{path.name}: file is larger than {MAX_FILE_BYTES} bytes"
        raise DataError(msg)


def _check_count(rows: list[Row]) -> None:
    if len(rows) > MAX_ROWS:
        msg = f"batch has more than {MAX_ROWS} rows"
        raise DataError(msg)


def _not_utf8(path: Path, exc: UnicodeDecodeError) -> DataError:
    return DataError(f"{path.name}: not UTF-8 text ({exc.reason})")


def load_jsonl(path: Path) -> tuple[Row, ...]:
    """Read one JSON object per line; blank lines are skipped."""
    _check_size(path)
    try:
        return _read_jsonl(path)
    except UnicodeDecodeError as exc:
        raise _not_utf8(path, exc) from exc


def _read_jsonl(path: Path) -> tuple[Row, ...]:
    rows: list[Row] = []
    # utf-8-sig also reads files saved with a byte order mark, as some editors do
    with path.open(encoding="utf-8-sig") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw, parse_constant=_no_constant)
            except json.JSONDecodeError as exc:
                msg = f"line {line_no}: not valid JSON ({exc.msg})"
                raise DataError(msg) from exc
            except (RecursionError, ValueError) as exc:
                msg = f"line {line_no}: not usable JSON (nested too deep or not a number)"
                raise DataError(msg) from exc
            if not isinstance(record, dict):
                msg = f"line {line_no}: expected a JSON object"
                raise DataError(msg)
            rows.append(make_row(record, line_no))
            _check_count(rows)
    return tuple(rows)


def load_csv(path: Path) -> tuple[Row, ...]:
    """Read a CSV file with a header that names a 'text' column."""
    _check_size(path)
    try:
        return _read_csv(path)
    except UnicodeDecodeError as exc:
        raise _not_utf8(path, exc) from exc


def _read_csv(path: Path) -> tuple[Row, ...]:
    rows: list[Row] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        try:
            if reader.fieldnames is None or "text" not in reader.fieldnames:
                msg = "line 1: the header has no 'text' column"
                raise DataError(msg)
            for record in reader:
                line_no = reader.line_num
                if None in record:
                    msg = f"line {line_no}: more values than header columns"
                    raise DataError(msg)
                rows.append(make_row(dict(record), line_no))
                _check_count(rows)
        except csv.Error as exc:
            msg = f"line {reader.line_num}: not a usable CSV row ({exc})"
            raise DataError(msg) from exc
    return tuple(rows)


def load_batch(path: Path) -> tuple[Row, ...]:
    """Load a batch by its extension (.jsonl or .csv)."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return load_jsonl(path)
    if suffix == ".csv":
        return load_csv(path)
    msg = f"{path.name}: expected a .jsonl or .csv file"
    raise DataError(msg)
