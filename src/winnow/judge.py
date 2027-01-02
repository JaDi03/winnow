"""judge.py: recompute a receipt or a subnet round, or measure a coreset on a local exam.

It reads only local files and opens no network connection, so a client's exam never leaves its
machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from winnow import eval_a
from winnow.canonical import canonical_json, rows_hash
from winnow.data import Row, load_batch, make_row
from winnow.hygiene.contamination import clean_exam
from winnow.receipt import ReceiptError, check_receipt, json_rows, read_json
from winnow.rounds import (
    chain_differences,
    client_delivery,
    read_round_file,
    registry_differences,
    score,
    score_differences,
)
from winnow.scoring import BASELINE_DRAWS
from winnow.seeds import minhash_seed, rng_for

if TYPE_CHECKING:
    from collections.abc import Sequence

    from winnow.canonical import JSONValue

MATCH, MISMATCH, BAD_INPUT = 0, 1, 2


def _coreset_rows(receipt: dict[str, JSONValue]) -> list[Row]:
    items = receipt.get("coreset")
    if not isinstance(items, list) or not items:
        msg = "the receipt has no 'coreset' rows"
        raise ReceiptError(msg)
    rows: list[Row] = []
    for n, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            msg = f"coreset row {n} must be an object"
            raise ReceiptError(msg)
        rows.append(make_row(dict(item), n))
    return rows


def measure_local(
    batch: Sequence[Row], coreset: Sequence[Row], exam: Sequence[Row]
) -> dict[str, JSONValue]:
    """Score the coreset and 8 random picks of its size from the batch on the client's exam."""
    if len(coreset) > len(batch):
        msg = "the coreset is larger than the batch"
        raise ReceiptError(msg)
    yours = set(batch)
    for n, row in enumerate(coreset, start=1):
        if row not in yours:
            msg = f"coreset row {n} is not in your batch"
            raise ReceiptError(msg)
    # seeded by the private exam, which only the client knows
    seed = minhash_seed("local", rows_hash(exam))
    kept = clean_exam([r.text for r in batch], [r.text for r in exam], seed).kept
    if not kept:
        msg = "every exam row is in the batch"
        raise ReceiptError(msg)
    exam_texts = [exam[i].text for i in kept]
    exam_labels = [str(exam[i].label) for i in kept]

    def f1(rows: Sequence[Row]) -> float:
        return eval_a.score_pick(
            [r.text for r in rows], [str(r.label) for r in rows], exam_texts, exam_labels
        )

    rng = rng_for("winnow/local-baseline", rows_hash(batch))
    draws = [
        f1([batch[int(i)] for i in rng.choice(len(batch), len(coreset), replace=False)])
        for _ in range(BASELINE_DRAWS)
    ]
    coreset_f1, base, sigma = f1(coreset), float(np.mean(draws)), float(np.std(draws))
    return {
        "coreset_f1": coreset_f1,
        "baseline_f1": base,
        "baseline_sigma": sigma,
        "gain": coreset_f1 - base,
        "gain_beyond_noise": max(0.0, coreset_f1 - base - sigma),
        "exam_rows": len(kept),
        "exam_removed": len(exam) - len(kept),
    }


def _labeled(rows: Sequence[Row], name: str) -> None:
    if any(r.label is None for r in rows):
        msg = f"every row of the {name} needs a label"
        raise ReceiptError(msg)


def registry_lines(text: str) -> list[dict[str, JSONValue]]:
    """Read the round registry: one JSON object a line."""
    lines = [json.loads(line) for line in text.splitlines() if line]
    if not all(isinstance(line, dict) for line in lines):
        msg = "every line of the registry must be a JSON object"
        raise ReceiptError(msg)
    return lines


def subnet_report(
    obj: dict[str, JSONValue],
    chain: dict[str, JSONValue] | None = None,
    registry: list[dict[str, JSONValue]] | None = None,
) -> dict[str, JSONValue]:
    """Recompute a published subnet round and say whether every number in it matches."""
    closed = read_round_file(obj)
    result = score(closed)
    differences = [] if chain is None else chain_differences(closed, chain)
    differences += score_differences(closed, obj, result)
    if registry is not None:
        differences += registry_differences(closed, registry, result)
    return {
        "match": not differences,
        "chain_checked": chain is not None,
        "registry_checked": registry is not None,
        "differences": cast("JSONValue", differences),
    }


def _holds_the_lot(file: dict[str, JSONValue], sent: Sequence[Row]) -> bool:
    batch = json_rows(file, "batch")
    if file.get("task") == "B":
        return Counter(batch) == Counter(sent)
    # type A: the curators saw part of the rows as sent, and the reserve sealed the rest
    seen = [*batch, *json_rows(file, "reserve")]
    labeled = Counter((r.text, r.label) for r in seen) == Counter((r.text, r.label) for r in sent)
    return labeled and Counter(batch) <= Counter(sent)


def client_differences(
    file: dict[str, JSONValue],
    receipt: dict[str, JSONValue],
    round_file: dict[str, JSONValue],
    sent: Sequence[Row],
) -> list[str]:
    """Rebuild a client round from its published file; list what differs from what was sent.

    The file must hold exactly the rows the client sent. Every score is then recomputed, and
    the receipt and the curator's view: a client who holds the published file needs nothing
    else from the coordinator, and compares it with the chain.
    """
    if not _holds_the_lot(file, sent):
        return ["published.json does not hold the rows you sent"]
    closed = read_round_file(file)
    result = score(closed)
    differences = score_differences(closed, file, result)
    fresh = client_delivery(closed, result, file)
    for name, given in (("receipt", receipt), ("round_file", round_file)):
        if canonical_json(fresh[name]) != canonical_json(given):
            differences.append(f"{name}: not the one the published round file gives")
    return differences


def _subnet(round_path: Path, chain_path: Path | None, registry_path: Path | None) -> int:
    chain = None if chain_path is None else read_json(chain_path)
    registry = (
        None if registry_path is None else registry_lines(registry_path.read_text(encoding="utf-8"))
    )
    report = subnet_report(read_json(round_path), chain, registry)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return MATCH if report["match"] else MISMATCH


def main(argv: Sequence[str] | None = None) -> int:
    """Run judge.py; exit 0 on a match, 1 on a mismatch and 2 on unusable input."""
    parser = argparse.ArgumentParser(prog="judge.py", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    rnd = sub.add_parser("round", help="recompute a receipt from its round file")
    rnd.add_argument("round_file", type=Path)
    rnd.add_argument("receipt", type=Path)
    local = sub.add_parser("local", help="measure a type A coreset on your own exam")
    local.add_argument("batch", type=Path, help="the batch you sent (.jsonl or .csv)")
    local.add_argument("receipt", type=Path, help="the receipt you got back")
    local.add_argument("exam", type=Path, help="your private exam (.jsonl or .csv)")
    subnet = sub.add_parser("subnet", help="recompute a subnet round from its published file")
    subnet.add_argument("round_file", type=Path, help="the file the validator published")
    subnet.add_argument("--chain", type=Path, help="what the chain revealed for that round")
    subnet.add_argument(
        "--registry", type=Path, help="the round registry, to check that round's line in it"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "subnet":
            return _subnet(args.round_file, args.chain, args.registry)
        if args.command == "round":
            differences = check_receipt(read_json(args.round_file), read_json(args.receipt))
            sys.stdout.write(
                json.dumps({"match": not differences, "differences": differences}, indent=2) + "\n"
            )
            return MISMATCH if differences else MATCH
        batch, exam = load_batch(args.batch), load_batch(args.exam)
        coreset = _coreset_rows(read_json(args.receipt))
        for rows, name in ((batch, "batch"), (exam, "exam"), (coreset, "coreset")):
            _labeled(rows, name)
        sys.stdout.write(json.dumps(measure_local(batch, coreset, exam), indent=2) + "\n")
    except Exception as exc:  # noqa: BLE001 - a failure on any input is unusable input, never a mismatch
        sys.stderr.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n")
        return BAD_INPUT
    return MATCH
