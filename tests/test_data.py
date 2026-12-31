from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from winnow import data
from winnow.data import DataError, Row, load_batch

if TYPE_CHECKING:
    from pathlib import Path


def write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8", newline="")
    return path


def test_jsonl_reads_text_label_and_source(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "b.jsonl",
        '{"text": "  hello  ", "label": "pos", "source": "2025-07"}\n\n{"text": "bye"}\n',
    )
    assert load_batch(path) == (
        Row(text="hello", label="pos", source="2025-07"),
        Row(text="bye", label=None, source=None),
    )


def test_csv_reads_the_same_rows(tmp_path: Path) -> None:
    path = write(tmp_path, "b.csv", 'text,label\r\n"a, quoted",neg\r\nplain,\r\n')
    assert load_batch(path) == (Row(text="a, quoted", label="neg"), Row(text="plain"))


def test_text_is_normalized_to_nfc(tmp_path: Path) -> None:
    decomposed = "cafe\u0301"
    path = write(tmp_path, "b.jsonl", f'{{"text": "{decomposed}"}}\n')
    assert load_batch(path)[0].text == "caf\u00e9"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not json\n", "line 1: not valid JSON"),
        ("[1, 2]\n", "line 1: expected a JSON object"),
        ('{"label": "x"}\n', "line 1: missing 'text'"),
        ('{"text": "ok"}\n{"text": "   "}\n', "line 2: 'text' is empty"),
        ('{"text": 5}\n', "line 1: 'text' must be a string"),
        ('{"text": "ok", "label": [1]}\n', "line 1: 'label' must be a string"),
    ],
)
def test_jsonl_errors_name_the_line(tmp_path: Path, content: str, message: str) -> None:
    path = write(tmp_path, "b.jsonl", content)
    with pytest.raises(DataError, match=message):
        load_batch(path)


def test_csv_without_text_column_is_refused(tmp_path: Path) -> None:
    path = write(tmp_path, "b.csv", "body,label\nx,y\n")
    with pytest.raises(DataError, match="no 'text' column"):
        load_batch(path)


def test_csv_with_extra_values_is_refused(tmp_path: Path) -> None:
    path = write(tmp_path, "b.csv", "text\nx,y\n")
    with pytest.raises(DataError, match="line 2: more values"):
        load_batch(path)


def test_unknown_extension_is_refused(tmp_path: Path) -> None:
    path = write(tmp_path, "b.txt", "x\n")
    with pytest.raises(DataError, match=r"expected a \.jsonl or \.csv"):
        load_batch(path)


def test_long_text_is_refused(tmp_path: Path) -> None:
    long_text = "a" * (data.MAX_TEXT_CHARS + 1)
    path = write(tmp_path, "b.jsonl", f'{{"text": "{long_text}"}}\n')
    with pytest.raises(DataError, match="longer than"):
        load_batch(path)


def test_row_limit_stops_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data, "MAX_ROWS", 2)
    path = write(tmp_path, "b.jsonl", '{"text": "a"}\n{"text": "b"}\n{"text": "c"}\n')
    with pytest.raises(DataError, match="more than 2 rows"):
        load_batch(path)


def test_file_size_limit_is_checked_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data, "MAX_FILE_BYTES", 10)
    path = write(tmp_path, "b.jsonl", '{"text": "more than ten bytes"}\n')
    with pytest.raises(DataError, match="larger than 10 bytes"):
        load_batch(path)


def test_files_with_a_byte_order_mark_load(tmp_path: Path) -> None:
    csv_file = tmp_path / "bom.csv"
    csv_file.write_bytes(b"\xef\xbb\xbftext,label\nhello,a\n")
    jsonl_file = tmp_path / "bom.jsonl"
    jsonl_file.write_bytes(b'\xef\xbb\xbf{"text": "hello", "label": "a"}\n')
    assert load_batch(csv_file) == load_batch(jsonl_file) == (Row("hello", "a"),)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('{"text": "hello \\ud800 world"}', "not valid Unicode"),
        ('{"text": "hello", "label": "\\udfff"}', "not valid Unicode"),
        ('{"text": "hello", "label": true}', "'label' must be a string"),
        ('{"text": "hello", "source": false}', "'source' must be a string"),
        ('{"text": "hello", "label": NaN}', "not usable JSON"),
        ("[" * 100_000 + "]" * 100_000, "not usable JSON"),
    ],
)
def test_unusable_values_are_refused_at_load(tmp_path: Path, content: str, message: str) -> None:
    path = write(tmp_path, "bad.jsonl", content + "\n")
    with pytest.raises(DataError, match=message):
        load_batch(path)


def test_a_csv_field_over_the_parser_limit_is_a_data_error(tmp_path: Path) -> None:
    path = write(tmp_path, "big.csv", "text\n" + "x" * 200_000 + "\n")
    with pytest.raises(DataError, match="line 1: not a usable CSV row"):
        load_batch(path)


@pytest.mark.parametrize("name", ["bad.jsonl", "bad.csv"])
def test_a_file_that_is_not_utf8_is_a_data_error(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(b"text\n\xff\xfe broken\n" if name.endswith(".csv") else b'{"text": "\xff"}\n')
    with pytest.raises(DataError, match="not UTF-8 text"):
        load_batch(path)
