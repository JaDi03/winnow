from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None, reason="run.sh runs on Linux and WSL"
)


def test_starting_the_miners_twice_is_refused_while_they_run(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/run.sh", tmp_path / "scripts/run.sh")
    env_file = tmp_path / "test.env"
    env_file.write_text("NETUID=831\nMINER_WALLET=miners\n", encoding="utf-8")
    (tmp_path / ".state/run").mkdir(parents=True)
    alive = subprocess.Popen(["sleep", "30"])  # noqa: S607 - a running process to point at
    try:
        (tmp_path / ".state/run/miner-skilled.pid").write_text(f"{alive.pid}\n", encoding="utf-8")
        done = subprocess.run(  # noqa: S603 - our own script
            ["bash", str(tmp_path / "scripts/run.sh"), str(env_file), "miners"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    finally:
        alive.kill()
        alive.wait()
    assert done.returncode == 1
    assert "the miners are already running" in done.stderr
    assert not (tmp_path / ".state/logs/miner-skilled.log").exists()
