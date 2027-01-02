"""The operator's API keys: each is shown once when made, and only its sha256 is kept.

The file is read again on every check, so a key revoked on disk stops working at once.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from typing import TYPE_CHECKING, cast

from winnow.canonical import parse_json

if TYPE_CHECKING:
    from pathlib import Path

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
KEY_PREFIX = "wnw_"


class KeyNameError(ValueError):
    """A key name that cannot be used, or a key file that is not one."""


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class KeyBook:
    """API keys by name, stored as hashes in one JSON file."""

    def __init__(self, path: Path) -> None:
        """Keep the keys in `path`."""
        self.path = path

    def _load(self) -> dict[str, str]:
        if not self.path.is_file():
            return {}
        obj = parse_json(self.path.read_bytes())
        if not isinstance(obj, dict) or not all(isinstance(v, str) for v in obj.values()):
            msg = f"{self.path} is not a file of API keys"
            raise KeyNameError(msg)
        return cast("dict[str, str]", obj)

    def _save(self, keys: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(keys, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        # only the validator's user reads the hashes
        tmp.chmod(0o600)
        tmp.replace(self.path)

    def new(self, name: str) -> str:
        """Make a key for `name` and return it; it is never shown again."""
        if not _NAME.fullmatch(name):
            msg = "a key name is 1 to 64 letters, digits, dots, dashes or underscores"
            raise KeyNameError(msg)
        keys = self._load()
        if name in keys:
            msg = f"there is already a key named {name}; revoke it first"
            raise KeyNameError(msg)
        key = KEY_PREFIX + secrets.token_urlsafe(32)
        keys[name] = _digest(key)
        self._save(keys)
        return key

    def revoke(self, name: str) -> bool:
        """Remove the key of `name`; return whether there was one."""
        keys = self._load()
        if keys.pop(name, None) is None:
            return False
        self._save(keys)
        return True

    def names(self) -> list[str]:
        """Return the names that have a key."""
        return sorted(self._load())

    def check(self, key: str) -> str | None:
        """Return the name a key belongs to, or None; every stored hash is compared."""
        digest = _digest(key)
        found = None
        for name, stored in sorted(self._load().items()):
            if hmac.compare_digest(stored, digest):
                found = name
        return found
