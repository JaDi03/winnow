"""Write one E16 round's results from its runs: the logs of every run, then results.json.

Kept apart from the Modal app so it runs and is tested without Modal.
"""

from __future__ import annotations

import json
import statistics
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


class CollectError(RuntimeError):
    """A round whose runs cannot make a results.json."""


def training_limit(filled: Mapping[str, int]) -> int:
    """Both lots train on the blocks the smaller one fills; a lot under one block is refused."""
    limit = min(filled.values())
    if limit < 1:
        msg = f"a lot fills no full block of Pythia tokens: {dict(filled)}"
        raise CollectError(msg)
    return limit


def summary(runs: Sequence[Mapping[str, object]], lots: Sequence[str]) -> dict[str, object]:
    """Per lot: every final exam loss, their mean and their sample standard deviation."""
    out: dict[str, object] = {}
    for lot in lots:
        values = [float(str(run["final_loss"])) for run in runs if run["lot"] == lot]
        out[lot] = {
            "values": values,
            "n": len(values),
            "mean": statistics.mean(values),
            "sample_stdev": statistics.stdev(values) if len(values) > 1 else None,
        }
    return out


def _write(path: Path, text: str) -> None:
    # bytes, not text: Windows would write \r\n and the files would differ between machines
    path.write_bytes(text.encode("utf-8"))


def write_round(
    out: Path,
    calls: Sequence[tuple[str, int]],
    outcomes: Sequence[object],
    results: dict[str, object],
    lots: Sequence[str],
) -> dict[str, object]:
    """Write the log of each finished run; write results.json only if every run finished.

    `outcomes[i]` is the run of `calls[i]`, a (lot, seed) pair, or the exception it raised.
    """
    (out / "logs").mkdir(parents=True, exist_ok=True)
    runs: list[Mapping[str, object]] = []
    failed: list[str] = []
    for (lot, seed), outcome in zip(calls, outcomes, strict=True):
        name = f"{lot}-seed{seed}"
        if isinstance(outcome, BaseException):
            failed.append(f"{name}: {outcome!r}")
            continue
        if not isinstance(outcome, dict):
            msg = f"{name} returned {type(outcome).__name__}, not a run"
            raise CollectError(msg)
        lines = outcome.get("log")
        text = "\n".join(str(line) for line in lines) if isinstance(lines, list) else ""
        _write(out / "logs" / f"{name}.log", text + "\n")
        runs.append(outcome)
    if failed:
        msg = "no results.json: " + "; ".join(failed)
        raise CollectError(msg)
    record = {**results, "final_loss": summary(runs, lots), "runs": runs}
    _write(out / "results.json", json.dumps(record, indent=1) + "\n")
    return record
