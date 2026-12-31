"""Seeds derived from public values, so anyone can redo every random draw of a round."""

from __future__ import annotations

import hashlib

import numpy as np
import numpy.typing as npt

PULSE_BYTES = 32


def derive_seed(*parts: str | bytes | int) -> int:
    """Hash the parts, each tagged and length-prefixed so no two lists collide, into a seed."""
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, bytes):
            tag, data = b"b", part
        elif isinstance(part, str):
            tag, data = b"s", part.encode("utf-8")
        else:
            tag, data = b"i", str(part).encode("ascii")
        digest.update(tag + len(data).to_bytes(8, "big") + data)
    return int.from_bytes(digest.digest(), "big")


def minhash_seed(*parts: str | bytes | int) -> int:
    """Seed of the MinHash permutations for one round, so no fixed public seed can be gamed."""
    return derive_seed("winnow/minhash", *parts) % 2**32


def rng_for(*parts: str | bytes | int) -> np.random.Generator:
    """Return a generator seeded only by public parts."""
    return np.random.default_rng(np.random.SeedSequence(derive_seed(*parts)))


def miner_permutation(round_seed: str, hotkey: str, n: int) -> npt.NDArray[np.int64]:
    """Return the order this hotkey sees: its position `p` holds batch row `perm[p]`."""
    return rng_for("winnow/permutation", round_seed, hotkey).permutation(n).astype(np.int64)


def exam_draw(
    pulse_randomness: bytes, reserve_hash: str, reserve_size: int, exam_size: int
) -> npt.NDArray[np.int64]:
    """Reserve rows drawn as the exam by the drand pulse at answer close, in ascending order."""
    if len(pulse_randomness) != PULSE_BYTES:
        msg = f"pulse randomness must be {PULSE_BYTES} bytes, got {len(pulse_randomness)}"
        raise ValueError(msg)
    if not 0 < exam_size <= reserve_size:
        msg = f"exam size {exam_size} must be between 1 and the reserve size {reserve_size}"
        raise ValueError(msg)
    rng = rng_for("winnow/exam", pulse_randomness, reserve_hash)
    picked = rng.choice(reserve_size, size=exam_size, replace=False)
    return np.sort(picked).astype(np.int64)
