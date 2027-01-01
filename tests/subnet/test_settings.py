from __future__ import annotations

import pytest

from winnow.subnet.settings import SPEC_VERSION, SettingsError, load


def test_the_defaults_run_a_coordinator_every_150_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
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
        150,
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
        ({"speed": 3}, "unknown setting speed"),
    ],
)
def test_unusable_settings_are_refused(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(SettingsError, match=message):
        load(**overrides)
