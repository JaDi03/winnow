"""Settings of the validator and the miner: the starter's environment variables plus Winnow's."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from winnow.subnet.core.config import Settings, detect_ip

ROLES = ("coordinator", "independent")
CURATOR_PROFILES = ("skilled", "baseline", "cheater")
POISONER_PROFILES = ("poisoner", "invalid")
PROFILES = CURATOR_PROFILES + POISONER_PROFILES
# the version of the scoring code, sent with every weight set; raise it with the subnet's
# weights_version when the scoring changes, so validators on older code are refused
SPEC_VERSION = 1
MAX_PORT = 65535


class SettingsError(ValueError):
    """A setting that the validator or the miner cannot run with."""


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value or default


@dataclass
class WinnowSettings(Settings):
    """What the starter reads (network, netuid, wallet, port, EMA, power) and what Winnow adds."""

    # the code's own version, never an environment variable
    spec_version: int = SPEC_VERSION

    # validator: the coordinator builds rounds; an independent validator rescores them
    role: str = field(default_factory=lambda: _env("WINNOW_ROLE", "coordinator"))
    coordinator_hotkey: str = field(default_factory=lambda: _env("COORDINATOR_HOTKEY", ""))
    pool_dir: str = field(default_factory=lambda: _env("POOL_DIR", "data/sn13"))
    rounds_dir: str = field(default_factory=lambda: _env("ROUNDS_DIR", ".state/rounds"))
    # a round keeps 191 blocks or more between its header and its secret, so back-to-back
    # rounds never make a miner seal three times in one 360-block epoch
    round_blocks: int = field(default_factory=lambda: int(_env("ROUND_BLOCKS", "170")))
    # the profiles take up to 4.1 s (E20) and a seal then waits for its block
    task_timeout: float = field(default_factory=lambda: float(_env("TASK_TIMEOUT", "60")))
    # miner: which of the five reference profiles this hotkey runs, and the recipes it sent
    profile: str = field(default_factory=lambda: _env("MINER_PROFILE", "baseline"))
    recipes_path: str = field(
        default_factory=lambda: _env("MINER_RECIPES_PATH", ".state/miner_recipes.json")
    )
    # the port published on chain when a reverse proxy listens in front; 0 publishes PORT
    external_port: int = field(default_factory=lambda: int(_env("EXTERNAL_PORT", "0")))
    # coordinator: the hashes of the clients' API keys, and their lots waiting for a round
    api_keys_path: str = field(
        default_factory=lambda: _env("API_KEYS_PATH", ".state/api_keys.json")
    )
    jobs_dir: str = field(default_factory=lambda: _env("JOBS_DIR", ".state/jobs"))

    @property
    def published_port(self) -> int:
        """Return the port validators reach: the proxy's when one listens in front, else PORT."""
        return self.external_port or self.port


def load(**overrides: object) -> WinnowSettings:
    """Read the settings from the environment, apply overrides and refuse unusable values."""
    settings = WinnowSettings()
    for key, value in overrides.items():
        if not hasattr(settings, key):
            msg = f"unknown setting {key}"
            raise SettingsError(msg)
        setattr(settings, key, value)
    if settings.role not in ROLES:
        msg = f"WINNOW_ROLE must be one of {', '.join(ROLES)}, not {settings.role!r}"
        raise SettingsError(msg)
    if settings.role == "independent" and not settings.coordinator_hotkey:
        msg = "an independent validator needs COORDINATOR_HOTKEY, the hotkey whose rounds it scores"
        raise SettingsError(msg)
    if settings.profile not in PROFILES:
        msg = f"MINER_PROFILE must be one of {', '.join(PROFILES)}, not {settings.profile!r}"
        raise SettingsError(msg)
    if settings.round_blocks <= 0:
        msg = "ROUND_BLOCKS must be a positive number of blocks"
        raise SettingsError(msg)
    if settings.task_timeout <= 0:
        msg = "TASK_TIMEOUT must be a positive number of seconds"
        raise SettingsError(msg)
    if not 0 <= settings.external_port <= MAX_PORT:
        msg = "EXTERNAL_PORT must be a port number, or 0 to publish PORT"
        raise SettingsError(msg)
    if settings.external_ip == "auto":
        settings.external_ip = detect_ip()
    return settings
