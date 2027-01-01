from __future__ import annotations

import re
from pathlib import Path

import pytest

from winnow.subnet.settings import SPEC_VERSION, SettingsError, load

ROOT = Path(__file__).resolve().parents[2]
# set by scripts/run.sh for each neuron, or by the code itself, never by the operator
SET_PER_NEURON = {
    "BT_WALLET",
    "BT_WALLET_HOTKEY",
    "EXTERNAL_PORT",
    "MINER_PROFILE",
    "MINER_RECIPES_PATH",
    "PORT",
    "ROUNDS_DIR",
    "SPEC_VERSION",
    "STATE_PATH",
    "WINNOW_ROLE",
}
# the starter's validator loop, which Winnow's validator does not run
UNUSED = {"SAMPLE_SIZE", "STEP_SECONDS"}


def _example_names() -> set[str]:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    return set(re.findall(r"^([A-Z_]+)=", text, flags=re.MULTILINE))


def test_the_env_example_names_every_setting_an_operator_can_change() -> None:
    sources = [ROOT / "src/winnow/subnet/settings.py", ROOT / "src/winnow/subnet/core/config.py"]
    read = set()
    for path in sources:
        read |= set(re.findall(r'_(?:env|int|float|bool)\("([A-Z_]+)"', path.read_text("utf-8")))
    run_sh = (ROOT / "scripts/run.sh").read_text(encoding="utf-8")
    read |= set(re.findall(r"\$\{([A-Z_]+):[?-]", run_sh)) - {"UV_PROJECT_ENVIRONMENT"}
    assert read - SET_PER_NEURON - UNUSED == _example_names()


def test_the_defaults_run_a_coordinator_every_170_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "WINNOW_ROLE",
        "ROUND_BLOCKS",
        "MINER_PROFILE",
        "COORDINATOR_HOTKEY",
        "EXTERNAL_IP",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = load()
    assert (settings.role, settings.round_blocks, settings.profile) == (
        "coordinator",
        170,
        "baseline",
    )
    assert (settings.ema_alpha, settings.weights_power) == (0.1, 2.0)


def test_the_environment_sets_the_role_and_the_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WINNOW_ROLE", "independent")
    monkeypatch.setenv("COORDINATOR_HOTKEY", "hk-coordinator")
    monkeypatch.setenv("MINER_PROFILE", "poisoner")
    monkeypatch.setenv("NETUID", "831")
    settings = load()
    assert (settings.role, settings.coordinator_hotkey, settings.profile, settings.netuid) == (
        "independent",
        "hk-coordinator",
        "poisoner",
        831,
    )


def test_a_neuron_publishes_its_own_port_unless_a_proxy_listens_in_front(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PORT", "18091")
    monkeypatch.delenv("EXTERNAL_PORT", raising=False)
    assert load().published_port == 18091
    monkeypatch.setenv("EXTERNAL_PORT", "8091")
    assert (load().port, load().published_port) == (18091, 8091)


def test_weights_carry_the_version_of_the_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPEC_VERSION", "0")
    assert load().spec_version == SPEC_VERSION == 1


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"role": "leader"}, "WINNOW_ROLE must be one of"),
        ({"role": "independent", "coordinator_hotkey": ""}, "needs COORDINATOR_HOTKEY"),
        ({"profile": "lucky"}, "MINER_PROFILE must be one of"),
        ({"round_blocks": 0}, "ROUND_BLOCKS must be a positive"),
        ({"external_port": 70000}, "EXTERNAL_PORT must be a port"),
        ({"external_port": -1}, "EXTERNAL_PORT must be a port"),
        ({"speed": 3}, "unknown setting speed"),
    ],
)
def test_unusable_settings_are_refused(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(SettingsError, match=message):
        load(**overrides)
