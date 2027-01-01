from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

COLLECT = Path(__file__).parent.parent / "experiments" / "e16" / "collect.py"
LOTS = ("curated", "random")
PAIRS = [(lot, seed) for lot in LOTS for seed in (0, 1, 2)]


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("e16_collect", COLLECT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


e16 = _module()


def _run(lot: str, seed: int) -> dict[str, object]:
    loss = [4.3, 4.31, 4.32][seed] + (0.0 if lot == "curated" else 0.2)
    return {"lot": lot, "seed": seed, "final_loss": loss, "log": [f"{lot} {seed}", "done"]}


def test_every_run_writes_its_log_and_the_summary_has_mean_and_sample_stdev(
    tmp_path: Path,
) -> None:
    record = e16.write_round(tmp_path, PAIRS, [_run(*pair) for pair in PAIRS], {"round": 1}, LOTS)
    written = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert written == record
    curated = written["final_loss"]["curated"]
    assert curated["values"] == [4.3, 4.31, 4.32]
    assert curated["mean"] == statistics.mean([4.3, 4.31, 4.32])
    assert curated["sample_stdev"] == statistics.stdev([4.3, 4.31, 4.32])
    assert curated["n"] == 3
    log = (tmp_path / "logs" / "random-seed2.log").read_bytes()
    assert log == b"random 2\ndone\n"


def test_a_failed_run_keeps_the_other_logs_and_writes_no_results(tmp_path: Path) -> None:
    outcomes: list[object] = [_run(*pair) for pair in PAIRS]
    outcomes[4] = RuntimeError("the exam loss is nan at step 5")
    with pytest.raises(e16.CollectError, match=r"random-seed1.*nan"):
        e16.write_round(tmp_path, PAIRS, outcomes, {"round": 1}, LOTS)
    assert not (tmp_path / "results.json").exists()
    logs = sorted(path.name for path in (tmp_path / "logs").iterdir())
    assert len(logs) == 5
    assert "random-seed1.log" not in logs


def test_a_lot_under_one_block_is_refused() -> None:
    assert e16.training_limit({"curated": 111, "random": 116}) == 111
    with pytest.raises(e16.CollectError, match="no full block"):
        e16.training_limit({"curated": 0, "random": 3})
