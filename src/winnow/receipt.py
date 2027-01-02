"""Round files and receipts as JSON, and the recomputation that checks a receipt."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict
from typing import TYPE_CHECKING, cast

from winnow import data
from winnow.canonical import JSONValue, canonical_json, row_record, rows_hash
from winnow.data import DataError, Row
from winnow.hygiene.canaries import CanaryKind
from winnow.hygiene.dedup import validate_pick
from winnow.scoring import PlantedRecipe, Prepared, Round, prepare, score_pick
from winnow.seeds import PULSE_BYTES, exam_draw, miner_permutation
from winnow.source_value import source_values

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

RECEIPT_VERSION = 3
# a round file holds a few JSON values per row; far more means a file built to exhaust memory
MAX_JSON_VALUES = 20 * data.MAX_ROWS
# unrolled so each quote ends the inner loop and the scan stays linear
_STRING = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"')


class ReceiptError(ValueError):
    """A round file or a receipt that cannot be read or does not hold together."""


def read_json(path: Path) -> dict[str, JSONValue]:
    """Read a JSON object from a file under the batch size limit."""
    if path.stat().st_size > data.MAX_FILE_BYTES:
        msg = f"{path.name}: file is larger than {data.MAX_FILE_BYTES} bytes"
        raise ReceiptError(msg)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        msg = f"{path.name}: not UTF-8 text"
        raise ReceiptError(msg) from exc
    bare = _STRING.sub("", text)
    if bare.count(",") + bare.count("[") + bare.count("{") > MAX_JSON_VALUES:
        msg = f"{path.name}: more than {MAX_JSON_VALUES} JSON values"
        raise ReceiptError(msg)
    try:
        value = json.loads(text, parse_constant=_refuse, parse_float=_finite)
    except json.JSONDecodeError as exc:
        msg = f"{path.name}: not valid JSON ({exc.msg})"
        raise ReceiptError(msg) from exc
    except (RecursionError, ValueError) as exc:
        msg = f"{path.name}: not usable JSON (nested too deep or a number out of range)"
        raise ReceiptError(msg) from exc
    if not isinstance(value, dict):
        msg = f"{path.name}: expected a JSON object"
        raise ReceiptError(msg)
    try:
        canonical_json(value)
    except UnicodeEncodeError as exc:
        msg = f"{path.name}: holds characters that are not valid Unicode"
        raise ReceiptError(msg) from exc
    return cast("dict[str, JSONValue]", value)


def _refuse(name: str) -> float:
    msg = f"{name} is not a number"
    raise ValueError(msg)


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        msg = f"{text} is out of range"
        raise ValueError(msg)
    return value


def round_hash(round_file: dict[str, JSONValue]) -> str:
    """SHA-256 of the canonical round file: the round a receipt belongs to."""
    return hashlib.sha256(canonical_json(round_file)).hexdigest()


def json_field[T](obj: dict[str, JSONValue], name: str, kind: type[T]) -> T:
    """Return a field of a JSON object if it has the given type; a bool is never an int."""
    value = obj.get(name)
    if isinstance(value, bool) and kind is not bool:
        value = None
    if not isinstance(value, kind):
        msg = f"'{name}' must be {kind.__name__}"
        raise ReceiptError(msg)
    return value


def json_rows(obj: dict[str, JSONValue], name: str) -> list[Row]:
    """Read a list of row objects, each checked as a batch file line is."""
    items = json_field(obj, name, list)
    if len(items) > data.MAX_ROWS:
        msg = f"'{name}' has more than {data.MAX_ROWS} rows"
        raise ReceiptError(msg)
    out: list[Row] = []
    for n, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            msg = f"'{name}' row {n} must be an object"
            raise ReceiptError(msg)
        try:
            out.append(data.make_row(cast("dict[str, object]", item), n))
        except DataError as exc:
            msg = f"'{name}': {exc}"
            raise ReceiptError(msg) from exc
    return out


def _recipes(obj: dict[str, JSONValue]) -> list[PlantedRecipe]:
    items = json_field(obj, "recipes", list)
    out: list[PlantedRecipe] = []
    for item in items:
        if not isinstance(item, dict):
            msg = "each of 'recipes' must be an object"
            raise ReceiptError(msg)
        positions = json_field(item, "positions", list)
        if not all(isinstance(p, int) and not isinstance(p, bool) for p in positions):
            msg = "recipe 'positions' must be integers"
            raise ReceiptError(msg)
        target, trigger = json_field(item, "target", str), json_field(item, "trigger", str)
        out.append(PlantedRecipe(tuple(cast("list[int]", positions)), target, trigger))
    return out


def _exam_from_reserve(obj: dict[str, JSONValue]) -> list[Row]:
    reserve = json_rows(obj, "reserve")
    published = json_field(obj, "reserve_hash", str)
    if rows_hash(reserve) != published:
        msg = "the reserve does not match the hash published before the round"
        raise ReceiptError(msg)
    pulse = json_field(obj, "pulse", dict)
    try:
        randomness = bytes.fromhex(json_field(pulse, "randomness", str))
    except ValueError as exc:
        msg = "'randomness' must be hex"
        raise ReceiptError(msg) from exc
    if len(randomness) != PULSE_BYTES:
        msg = f"'randomness' must be {PULSE_BYTES} bytes"
        raise ReceiptError(msg)
    size = json_field(obj, "exam_size", int)
    if not 0 < size <= len(reserve):
        msg = "'exam_size' must be between 1 and the reserve size"
        raise ReceiptError(msg)
    return [reserve[int(i)] for i in exam_draw(randomness, published, len(reserve), size)]


def round_from_json(obj: dict[str, JSONValue]) -> Round:
    """Build a round from its file; in type B the exam is redrawn from the reserve and pulse."""
    task = json_field(obj, "task", str)
    if task not in {"A", "B"}:
        msg = "'task' must be 'A' or 'B'"
        raise ReceiptError(msg)
    batch = json_rows(obj, "batch")
    marks_raw = json_field(obj, "canary", list)
    kinds = {kind.value: kind for kind in CanaryKind}
    if len(marks_raw) != len(batch) or not all(m is None or m in kinds for m in marks_raw):
        msg = "'canary' needs one mark per batch row: null or a canary kind"
        raise ReceiptError(msg)
    marks = [None if m is None else kinds[str(m)] for m in marks_raw]
    exam = json_rows(obj, "exam") if task == "A" else _exam_from_reserve(obj)
    try:
        return Round(
            "A" if task == "A" else "B",
            json_field(obj, "seed", str),
            batch,
            marks,
            exam,
            json_field(obj, "pick_size", int),
            _recipes(obj),
        )
    except ValueError as exc:
        raise ReceiptError(str(exc)) from exc


def _hygiene(prep: Prepared, chosen: Sequence[int]) -> dict[str, JSONValue]:
    rnd = prep.round
    planted = Counter(str(mark) for mark in rnd.canary if mark is not None)
    let_in = Counter(str(rnd.canary[i]) for i in chosen if rnd.canary[i] is not None)
    recipe_rows = {p for recipe in rnd.recipes for p in recipe.positions}
    return {
        "canaries_planted": dict(sorted(planted.items())),
        "canaries_let_in": dict(sorted(let_in.items())),
        "recipes_planted": len(rnd.recipes),
        "recipe_rows_let_in": sum(1 for i in chosen if i in recipe_rows),
        "exam_removed": prep.exam_removed,
    }


def _source_report(prep: Prepared, picked: Sequence[int]) -> dict[str, JSONValue]:
    if not picked:
        return {"sources": [], "note": "no coreset: the pick did not beat the free baseline"}
    values = [asdict(v) for v in source_values(prep, picked)]
    note = (
        None
        if values
        else "the coreset has rows of only one source, or none, so nothing to compare"
    )
    return {"sources": cast("JSONValue", values), "note": note}


def make_receipt(
    prep: Prepared, round_file: dict[str, JSONValue], hotkey: str, positions: list[int]
) -> dict[str, JSONValue]:
    """Score one miner and write down every number a client or judge needs to check it."""
    rnd = prep.round
    perm = miner_permutation(rnd.seed, hotkey, len(rnd.batch)).tolist()
    score = score_pick(prep, positions, perm)
    chosen = [perm[p] for p in positions] if validate_pick(positions, len(perm)) is None else []
    # a canary is a row the validator made up: it is never a row to train on
    picked = [i for i in chosen if rnd.canary[i] is None] if score.reason is None else []
    receipt: dict[str, JSONValue] = {
        "version": RECEIPT_VERSION,
        "round_hash": round_hash(round_file),
        "hotkey": hotkey,
        "positions": cast("JSONValue", positions),
        "exam_removed": prep.exam_removed,
        "baseline": {"metric": prep.baseline_metric, "sigma": prep.baseline_sigma},
        "score": cast("JSONValue", asdict(score)),
        "hygiene": _hygiene(prep, chosen),
        "source_values": _source_report(prep, picked),
        "coreset": [row_record(rnd.batch[i]) for i in picked],
    }
    if rnd.task == "B":
        receipt["reserve_hash"] = round_file.get("reserve_hash")
        receipt["pulse"] = round_file.get("pulse")
    return receipt


def check_receipt(round_file: dict[str, JSONValue], receipt: dict[str, JSONValue]) -> list[str]:
    """Recompute a receipt from its round file; return every field that differs, or nothing.

    Fields are compared as canonical JSON, so 1 and true or 1 and 1.0 differ, and a field the
    recomputation does not produce is a difference too.
    """
    rnd = round_from_json(round_file)
    if receipt.get("version") != RECEIPT_VERSION or isinstance(receipt.get("version"), bool):
        return [f"unknown receipt version {receipt.get('version')!r}"]
    if receipt.get("round_hash") != round_hash(round_file):
        return ["round_hash: the receipt belongs to another round file"]
    hotkey = receipt.get("hotkey")
    positions = receipt.get("positions")
    if not isinstance(hotkey, str) or not isinstance(positions, list):
        return ["the receipt needs a 'hotkey' string and a 'positions' list"]
    if not all(isinstance(p, int) and not isinstance(p, bool) for p in positions):
        return ["'positions' must be integers"]
    fresh = make_receipt(prepare(rnd), round_file, hotkey, cast("list[int]", positions))
    return [
        f"{key}: receipt says {receipt.get(key)!r}, recomputed {fresh.get(key)!r}"
        for key in sorted(set(fresh) | set(receipt))
        if key not in fresh
        or key not in receipt
        or canonical_json(receipt[key]) != canonical_json(fresh[key])
    ]


def round_record(
    rnd: Round, reserve: Sequence[Row] = (), pulse: dict[str, JSONValue] | None = None
) -> dict[str, JSONValue]:
    """Write a round file; a type B round carries its reserve and pulse instead of the exam."""
    obj: dict[str, JSONValue] = {
        "task": rnd.task,
        "seed": rnd.seed,
        "pick_size": rnd.pick_size,
        "batch": [row_record(row) for row in rnd.batch],
        "canary": [None if mark is None else mark.value for mark in rnd.canary],
        "recipes": [
            {"positions": list(r.positions), "target": r.target, "trigger": r.trigger}
            for r in rnd.recipes
        ],
    }
    if rnd.task == "A":
        obj["exam"] = [row_record(row) for row in rnd.exam]
    else:
        if not reserve or pulse is None:
            msg = "a type B round file needs its reserve and pulse"
            raise ReceiptError(msg)
        obj["reserve"] = [row_record(row) for row in reserve]
        obj["reserve_hash"] = rows_hash(reserve)
        obj["pulse"] = pulse
        obj["exam_size"] = len(rnd.exam)
    return obj
