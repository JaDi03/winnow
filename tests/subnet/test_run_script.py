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


def _fake_checkout(tmp_path: Path, env: str) -> tuple[Path, dict[str, str]]:
    """Copy run.sh next to a fake uv and a fake python that prints the ports it gets."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/run.sh", tmp_path / "scripts/run.sh")
    fake_bin, venv_bin = tmp_path / "fakebin", tmp_path / "venv/bin"
    fake_bin.mkdir()
    venv_bin.mkdir(parents=True)
    (fake_bin / "uv").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (venv_bin / "python").write_text(
        '#!/usr/bin/env bash\necho "$BT_WALLET_HOTKEY $HOST $PORT $EXTERNAL_PORT"\n',
        encoding="utf-8",
    )
    for script in (fake_bin / "uv", venv_bin / "python"):
        script.chmod(0o755)
    env_file = tmp_path / "test.env"
    env_file.write_text(env, encoding="utf-8")
    run_env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "UV_PROJECT_ENVIRONMENT": str(tmp_path / "venv"),
    }
    return env_file, run_env


def _run(
    tmp_path: Path, env_file: Path, run_env: dict[str, str], *args: str
) -> tuple[int, str, str]:
    done = subprocess.run(  # noqa: S603 - our own script
        ["bash", str(tmp_path / "scripts/run.sh"), str(env_file), *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env=run_env,
    )
    return done.returncode, done.stdout.strip(), done.stderr


BEHIND_PROXY = (
    "NETUID=831\nMINER_WALLET=miners\nOWNER_WALLET=owner\nOWNER_HOTKEY=default\n"
    "EXTERNAL_IP=192.0.2.10\nHOST=127.0.0.1\nLISTEN_PORT_OFFSET=10000\n"
)


def test_behind_the_proxy_a_neuron_listens_on_its_port_plus_the_offset(tmp_path: Path) -> None:
    env_file, run_env = _fake_checkout(tmp_path, BEHIND_PROXY)
    assert _run(tmp_path, env_file, run_env, "miner", "poisoner")[:2] == (
        0,
        "poisoner 127.0.0.1 18094 8094",
    )
    assert _run(tmp_path, env_file, run_env, "coordinator")[:2] == (
        0,
        "default 127.0.0.1 18090 8090",
    )


def test_without_an_offset_a_miner_publishes_the_port_it_listens_on(tmp_path: Path) -> None:
    env_file, run_env = _fake_checkout(tmp_path, "NETUID=831\nMINER_WALLET=miners\nHOST=0.0.0.0\n")
    assert _run(tmp_path, env_file, run_env, "miner", "skilled")[:2] == (
        0,
        "skilled 0.0.0.0 8091 8091",
    )


@pytest.mark.parametrize("name", ["nobody", ""])
def test_an_unknown_miner_is_refused(tmp_path: Path, name: str) -> None:
    env_file, run_env = _fake_checkout(tmp_path, BEHIND_PROXY)
    code, out, err = _run(tmp_path, env_file, run_env, "miner", *([name] if name else []))
    assert (code, out) == (1, "")
    assert "unknown miner" in err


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
