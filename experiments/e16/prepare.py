"""Build the E16 data from a closed type B round: the curated pick, a random pick, the exam.

The curated pick is what one curator sealed for the round, taken only if the round's score
accepted it. The random pick comes from the clean rows of the same view, the rows the round's
own random baseline draws from, with a published seed until it holds as many tokens as the
curated one. The exam is the one the round was scored on, after its batch copies are removed.

Run: uv run python experiments/e16/prepare.py ROUND_FILE HOTKEY OUT_DIR [--seed N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from winnow import eval_b, scoring
from winnow.canonical import parse_json
from winnow.rounds import (
    exam_rows,
    from_bitmap,
    read_round_file,
    score,
    view,
    view_round,
    view_rows,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from winnow.canonical import JSONValue
    from winnow.data import Row
    from winnow.rounds import Closed
    from winnow.scoring import Score

DEFAULT_SEED = 16


class PrepareError(ValueError):
    """A round that cannot give E16 its two picks."""


def _tokens(rows: Sequence[Row]) -> int:
    return sum(len(eval_b.tokenize(row.text)) for row in rows)


@dataclass(frozen=True, slots=True)
class Picks:
    """A curator's clean rows, its accepted pick, the scored exam and the pick's score."""

    clean: list[Row]
    curated: list[Row]
    exam: list[Row]
    score: Score


def curated_rows(closed: Closed, hotkey: str) -> Picks:
    """Take the curator's pick the way the round scored it, or refuse it with the round's reason.

    A pick the score rejected (sealed out of time, malformed, empty, letting hard canaries in,
    over the budget, or a copy of an earlier pick) has no metric and is refused. An accepted
    pick that did not beat the baseline is kept, so no round is left out for its result.
    """
    sealed = closed.sealed
    if sealed.draft.task != "B":
        msg = "E16 uses a type B round: unlabeled text for a language model"
        raise PrepareError(msg)
    answer = closed.answers.get(hotkey)
    if answer is None or hotkey not in closed.curators:
        msg = f"{hotkey} sealed no answer in round {sealed.draft.index}"
        raise PrepareError(msg)
    scored = score(closed).curators[hotkey]
    if scored.metric == 0.0:
        msg = f"round {sealed.draft.index} rejected the pick of {hotkey}: {scored.reason}"
        raise PrepareError(msg)
    curator = view(sealed, hotkey)
    rows = view_rows(sealed, curator)
    positions = from_bitmap(answer.bitmap, len(curator.ids))
    marks = [sealed.marks[curator.ids[i]] for i in curator.permutation]
    exam = exam_rows(sealed, closed.close_pulse)
    kept = scoring.prepare(view_round(sealed, curator, exam)).exam_kept
    return Picks(
        [row for row, mark in zip(rows, marks, strict=True) if mark is None],
        [rows[p] for p in positions],
        [exam[i] for i in kept],
        scored,
    )


def random_rows(rows: Sequence[Row], tokens: int, seed: int) -> list[Row]:
    """Draw rows at random, skipping each one that would pass `tokens`."""
    order = np.random.default_rng(seed).permutation(len(rows))
    picked: list[Row] = []
    total = 0
    for i in order:
        row = rows[int(i)]
        size = len(eval_b.tokenize(row.text))
        if total + size > tokens:
            continue
        picked.append(row)
        total += size
    return picked


def _write_jsonl(path: Path, rows: Sequence[Row]) -> str:
    text = "".join(json.dumps({"text": row.text}, ensure_ascii=False) + "\n" for row in rows)
    # bytes, not text: Windows would write \r\n and the hash would not match the file
    data = text.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def prepare(round_path: Path, hotkey: str, out: Path, seed: int = DEFAULT_SEED) -> JSONValue:
    """Write curated.jsonl, random.jsonl, exam.jsonl and manifest.json; return the manifest."""
    obj = parse_json(round_path.read_bytes())
    if not isinstance(obj, dict):
        msg = "a round file is a JSON object"
        raise PrepareError(msg)
    closed = read_round_file(obj)
    picks = curated_rows(closed, hotkey)
    curated, exam = picks.curated, picks.exam
    tokens = _tokens(curated)
    random = random_rows(picks.clean, tokens, seed)
    out.mkdir(parents=True, exist_ok=True)
    manifest: JSONValue = {
        "netuid": obj.get("netuid"),
        "round": closed.sealed.draft.index,
        "task": closed.sealed.draft.task,
        "target": closed.sealed.draft.target,
        "header_block": closed.header_block,
        "close_block": closed.close_block,
        "close_pulse": closed.close_pulse.number,
        "curator": hotkey,
        "curator_score": picks.score.score,
        "curator_reason": picks.score.reason,
        "random_seed": seed,
        "clean_view_rows": len(picks.clean),
        "files": {
            "curated.jsonl": {
                "rows": len(curated),
                "tokens": tokens,
                "sha256": _write_jsonl(out / "curated.jsonl", curated),
            },
            "random.jsonl": {
                "rows": len(random),
                "tokens": _tokens(random),
                "sha256": _write_jsonl(out / "random.jsonl", random),
            },
            "exam.jsonl": {
                "rows": len(exam),
                "tokens": _tokens(exam),
                "sha256": _write_jsonl(out / "exam.jsonl", exam),
            },
        },
        "round_file_sha256": hashlib.sha256(round_path.read_bytes()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare the E16 data from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("round_file", type=Path)
    parser.add_argument("hotkey")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    manifest = prepare(args.round_file, args.hotkey, args.out_dir, args.seed)
    print(json.dumps(manifest, indent=1))  # noqa: T201 - the manifest is the command's output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
