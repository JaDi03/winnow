"""A round on chain: the validator's header and secret, the miners' sealed answers, the pulses.

Every read goes through `Chain`, so the coordinator, an independent validator and the
recompute script read a round the same way and build the same chain file.
`SdkChain` is the Bittensor SDK behind it, and the only part that writes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

from winnow.rounds import CHAIN_FORMAT, SECRET_BYTES, Header, Pulse, RoundError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from winnow.canonical import JSONValue
    from winnow.rounds import ChainPlace, Closed

# the chain reveals the sealed answers within this many blocks after the close
REVEAL_WINDOW = 20
HEADER_BYTES = 96
# a chain that makes no block for this long on top of the expected time is stalled
STALL_SECONDS = 120.0
# drand quicknet, the beacon the chain stores: round 1 at this Unix time, then one round every
# 3 s (the same numbers as bittensor/timelock.py)
QUICKNET_GENESIS = 1_692_803_367
QUICKNET_PERIOD = 3
# one block of margin: a block's timestamp is the start of its slot, which can come before
# the header was sent
SEED_MARGIN_SECONDS = 12.0
_HASH_BYTES = 32


class ChainError(RuntimeError):
    """A chain read or write that failed, or chain data that does not hold together."""


class Chain(Protocol):
    """The reads a round needs; params and values as the SDK gives them."""

    async def head(self) -> int:
        """Return the number of the newest block."""
        ...

    async def query(
        self, pallet: str, item: str, params: Sequence[object], *, block: int | None = None
    ) -> object:
        """Return a storage value at a block (the newest one if None), or None if unset."""
        ...


def header_payload(header: Header) -> bytes:
    """Return the 96 bytes the coordinator commits when it opens a round: the three hashes."""
    return b"".join(
        bytes.fromhex(value)
        for value in (header.open_hash, header.reserve_hash, header.secret_hash)
    )


def header_from_payload(data: bytes) -> Header:
    """Read the three hashes back from a header commitment."""
    if len(data) != HEADER_BYTES:
        msg = f"a round header has {HEADER_BYTES} bytes, this commitment has {len(data)}"
        raise ChainError(msg)
    return Header(data[:_HASH_BYTES].hex(), data[_HASH_BYTES:64].hex(), data[64:].hex())


def revealed_bytes(value: object) -> bytes:
    """Return the bytes the chain revealed, from the text the SDK gives for them.

    The SDK gives UTF-8 as text, and anything else, or text that starts with 0x, as 0x-hex.
    """
    if isinstance(value, bytes):
        return value
    if not isinstance(value, str):
        msg = f"revealed data must be text, got {type(value).__name__}"
        raise ChainError(msg)
    if value.startswith("0x"):
        try:
            return bytes.fromhex(value[2:])
        except ValueError as exc:
            msg = "revealed 0x data is not hex"
            raise ChainError(msg) from exc
    return value.encode("utf-8")


def _registration(value: object, where: str) -> tuple[int, list[object]]:
    """Block and fields of a CommitmentOf value."""
    if not isinstance(value, dict):
        msg = f"{where} has no commitment"
        raise ChainError(msg)
    record = cast("dict[str, object]", value)
    info, block = record.get("info"), record.get("block")
    fields = info.get("fields") if isinstance(info, dict) else None
    if not isinstance(block, int) or not isinstance(fields, list):
        msg = f"{where} has a commitment the SDK did not decode as expected"
        raise ChainError(msg)
    return block, fields


def _plain_bytes(fields: Iterable[object], where: str) -> bytes:
    """Join the Raw fields of a plain commitment."""
    data = b""
    for entry in fields:
        items = entry.items() if isinstance(entry, dict) else ()
        for variant, value in items:
            if not (str(variant).startswith("Raw") or variant == "BigRaw"):
                msg = f"{where} holds a {variant} field, not plain bytes"
                raise ChainError(msg)
            data += revealed_bytes(value)
    return data


async def read_plain(chain: Chain, netuid: int, hotkey: str, block: int) -> tuple[int, bytes]:
    """Return the block and bytes of the plain commitment a hotkey held at a block."""
    where = f"{hotkey} at block {block}"
    value = await chain.query("Commitments", "CommitmentOf", [netuid, hotkey], block=block)
    sealed_in, fields = _registration(value, where)
    return sealed_in, _plain_bytes(fields, where)


async def last_stored_round(chain: Chain, block: int) -> int:
    """Return the newest drand round the chain had stored at a block."""
    value = await chain.query("Drand", "LastStoredRound", [], block=block)
    if not isinstance(value, int):
        msg = f"no drand round stored at block {block}"
        raise ChainError(msg)
    return value


async def read_pulse(chain: Chain, number: int, block: int | None = None) -> Pulse:
    """Return a drand pulse the chain stored."""
    value = await chain.query("Drand", "Pulses", [number], block=block)
    randomness = value.get("randomness") if isinstance(value, dict) else None
    if not isinstance(randomness, str):
        msg = f"the chain does not hold drand round {number}"
        raise ChainError(msg)
    try:
        return Pulse(number, bytes.fromhex(randomness.removeprefix("0x")))
    except (ValueError, RoundError) as exc:
        msg = f"drand round {number} on chain is not a pulse"
        raise ChainError(msg) from exc


async def first_block_storing(chain: Chain, number: int, start: int, end: int) -> int:
    """Return the first block in [start, end] that stores drand round `number` or a later one."""
    if await last_stored_round(chain, end) < number:
        msg = f"drand round {number} was not stored by block {end}"
        raise ChainError(msg)
    low, high = start, end
    while low < high:
        middle = (low + high) // 2
        if await last_stored_round(chain, middle) >= number:
            high = middle
        else:
            low = middle + 1
    return low


def drand_round_at(seconds: float) -> int:
    """Return the newest drand quicknet round published at a Unix time."""
    return max(1, int((seconds - QUICKNET_GENESIS) // QUICKNET_PERIOD) + 1)


async def block_seconds(chain: Chain, block: int) -> float:
    """Return the Unix time of a block, as its timestamp on chain gives it."""
    value = await chain.query("Timestamp", "Now", [], block=block)
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"no timestamp at block {block}"
        raise ChainError(msg)
    return value / 1000


async def seed_round(chain: Chain, header_block: int) -> int:
    """Return the drand round of a round's seed, one nobody had seen when the header went in.

    The chain stores drand pulses a few rounds late, so the next pulse it stores was already
    public. The seed is the first round drand publishes after the header block's time and a
    margin.
    """
    return drand_round_at(await block_seconds(chain, header_block) + SEED_MARGIN_SECONDS) + 1


async def seed_pulse(chain: Chain, header_block: int, head: int) -> Pulse:
    """Return the seed pulse of the round whose header went in at `header_block`."""
    number = await seed_round(chain, header_block)
    stored = await first_block_storing(chain, number, header_block + 1, head)
    return await read_pulse(chain, number, block=stored)


async def close_block(chain: Chain, reveal_round: int, header_block: int, head: int) -> int:
    """Return the last block before the chain stored the round's reveal pulse."""
    return await first_block_storing(chain, reveal_round, header_block, head) - 1


@dataclass(frozen=True, slots=True)
class Revealed:
    """What the chain revealed for a hotkey, and the block the hotkey sealed it in."""

    block: int
    data: bytes


async def read_revealed(
    chain: Chain, netuid: int, hotkey: str, close: int, *, last: bool
) -> Revealed | None:
    """Return the first (an answer) or last (a recipe copy) entry revealed in the window.

    A hotkey that curates and poisons seals its answer and then its copy in one commitment,
    and the chain reveals each field in order. The sealing block is the commitment's block
    just before the reveal, so a commitment replaced after the close shows a late block.
    """
    end = close + REVEAL_WINDOW
    value = await chain.query("Commitments", "RevealedCommitments", [netuid, hotkey], block=end)
    entries = value if isinstance(value, list) else []
    window: list[tuple[bytes, int]] = []
    for entry in entries:
        if not (isinstance(entry, (list, tuple)) and len(entry) == 2):  # noqa: PLR2004 - a pair
            msg = f"{hotkey} has a revealed entry the SDK did not decode as expected"
            raise ChainError(msg)
        data, revealed_in = entry
        if isinstance(revealed_in, int) and close < revealed_in <= end:
            window.append((revealed_bytes(data), revealed_in))
    if not window:
        return None
    data, revealed_in = window[-1] if last else window[0]
    before = await chain.query(
        "Commitments", "CommitmentOf", [netuid, hotkey], block=revealed_in - 1
    )
    sealed_in, _ = _registration(before, f"{hotkey} at block {revealed_in - 1}")
    return Revealed(sealed_in, data)


@dataclass(frozen=True, slots=True)
class RoundOnChain:
    """Where a round lives on chain; every field is in the file the coordinator publishes."""

    netuid: int
    validator: str
    header_block: int
    secret_block: int
    reveal_round: int
    curators: tuple[str, ...]
    poisoners: tuple[str, ...]


def where_of(closed: Closed, place: ChainPlace) -> RoundOnChain:
    """Return where a published round lives on chain, from its file alone."""
    return RoundOnChain(
        place.netuid,
        place.validator,
        closed.header_block,
        place.secret_block,
        closed.close_pulse.number,
        closed.curators,
        tuple(sorted({hotkey for hotkey, _ in closed.sealed.sent})),
    )


@dataclass(frozen=True, slots=True)
class ChainRound:
    """A closed round as the chain holds it: header, pulses, secret, answers and copies."""

    header: Header
    header_block: int
    seed_pulse: Pulse
    secret: bytes
    close_block: int
    close_pulse: Pulse
    answers: Mapping[str, Revealed]
    copies: Mapping[str, Revealed]

    def record(self) -> dict[str, JSONValue]:
        """Return the round as a chain file (CHAIN_FORMAT)."""
        answers: list[JSONValue] = [
            {"hotkey": hotkey, "block": found.block, "bitmap": found.data.hex()}
            for hotkey, found in sorted(self.answers.items())
        ]
        copies: list[JSONValue] = [
            {"hotkey": hotkey, "block": found.block, "data": found.data.hex()}
            for hotkey, found in sorted(self.copies.items())
        ]
        return {
            "format": CHAIN_FORMAT,
            "header": {**self.header.record(), "block": self.header_block},
            "seed_pulse": self.seed_pulse.record(),
            "secret": self.secret.hex(),
            "close_block": self.close_block,
            "close_pulse": self.close_pulse.record(),
            "answers": answers,
            "copies": copies,
        }


async def read_round(chain: Chain, where: RoundOnChain) -> ChainRound:
    """Read a closed round from the chain, once its reveal window has ended."""
    head = await chain.head()
    header_in, payload = await read_plain(chain, where.netuid, where.validator, where.header_block)
    header = header_from_payload(payload)
    seed = await seed_pulse(chain, header_in, head)
    _, secret = await read_plain(chain, where.netuid, where.validator, where.secret_block)
    if len(secret) != SECRET_BYTES:
        msg = f"the round secret has {SECRET_BYTES} bytes, this commitment has {len(secret)}"
        raise ChainError(msg)
    close = await close_block(chain, where.reveal_round, header_in, head)
    if close + REVEAL_WINDOW > head:
        msg = f"the reveal window ends at block {close + REVEAL_WINDOW}; the chain is at {head}"
        raise ChainError(msg)
    close_pulse = await read_pulse(chain, where.reveal_round)
    answers: dict[str, Revealed] = {}
    for hotkey in sorted(set(where.curators)):
        found = await read_revealed(chain, where.netuid, hotkey, close, last=False)
        if found is not None:
            answers[hotkey] = found
    copies: dict[str, Revealed] = {}
    for hotkey in sorted(set(where.poisoners)):
        found = await read_revealed(chain, where.netuid, hotkey, close, last=True)
        if found is not None:
            copies[hotkey] = found
    return ChainRound(header, header_in, seed, secret, close, close_pulse, answers, copies)


async def chain_file(chain: Chain, where: RoundOnChain) -> dict[str, JSONValue]:
    """Read a closed round from the chain into a chain file (CHAIN_FORMAT)."""
    return (await read_round(chain, where)).record()


class SdkChain:
    """The Bittensor SDK behind `Chain`, plus the two writes: plain and sealed commitments.

    `client` is an open `bittensor.Subtensor` used as an async context manager.
    """

    def __init__(self, client: object) -> None:
        """Wrap an open SDK client."""
        self._client = client

    async def head(self) -> int:
        """Return the number of the newest block."""
        return int(await self._sdk().block())

    async def query(
        self, pallet: str, item: str, params: Sequence[object], *, block: int | None = None
    ) -> object:
        """Return a storage value at a block, as the SDK decodes it."""
        import bittensor as bt  # noqa: PLC0415 - the SDK installs only with the subnet extra

        descriptor = getattr(getattr(bt.storage, pallet), item)
        return await self._sdk().query(descriptor, list(params) or None, block=block)

    def _sdk(self) -> SdkClient:
        return cast("SdkClient", self._client)

    async def _commit(self, wallet: object, netuid: int, info: dict[str, object]) -> int:
        import bittensor as bt  # noqa: PLC0415 - the SDK installs only with the subnet extra

        call = bt.calls.Commitments.set_commitment(netuid=netuid, info=info)
        result = await self._sdk().submit_call(call, wallet, signer="hotkey")
        if not result.success:
            msg = f"the chain refused the commitment: {result.message}"
            raise ChainError(msg)
        hotkey = cast("str", getattr(getattr(wallet, "hotkey"), "ss58_address"))  # noqa: B009
        value = await self.query("Commitments", "CommitmentOf", [netuid, hotkey])
        block, _ = _registration(value, f"{hotkey} after its commitment")
        return block

    async def commit_plain(self, wallet: object, netuid: int, payload: bytes) -> int:
        """Commit bytes anyone can read at once; return the block it went in."""
        from bittensor.intents.commitments import commitment_info  # noqa: PLC0415

        info, _ = commitment_info(payload.hex(), encoding="hex")
        return await self._commit(wallet, netuid, info)

    async def seal(
        self, wallet: object, netuid: int, payloads: Sequence[bytes], reveal_round: int
    ) -> int:
        """Commit payloads the chain reveals at a drand round, one field each, in order."""
        from bittensor.intents.commitments import commitment_info  # noqa: PLC0415

        fields: list[object] = []
        for payload in payloads:
            info, actual = commitment_info(payload.hex(), encoding="hex", reveal_round=reveal_round)
            if actual != reveal_round:
                msg = f"drand round {reveal_round} was sealed for round {actual}"
                raise ChainError(msg)
            fields.extend(cast("list[object]", info["fields"]))
        return await self._commit(wallet, netuid, {"fields": fields})

    async def reveal_round_after(self, blocks: int) -> int:
        """Return the drand round published `blocks` blocks from now, at the chain's block time."""
        import bittensor as bt  # noqa: PLC0415 - the SDK installs only with the subnet extra

        seconds = float(await self._sdk().block_time()) * blocks
        return int(bt.timelock.round_at(time.time() + seconds))

    async def block_time(self) -> float:
        """Return the seconds per block, as the chain reports it."""
        return float(await self._sdk().block_time())

    async def wait_until(self, block: int) -> int:
        """Wait for the chain to reach a block; a chain that stalls for twice that long fails."""
        sdk = self._sdk()
        ahead = max(block - await sdk.block(), 1)
        timeout = float(await sdk.block_time()) * ahead * 2 + STALL_SECONDS
        try:
            header = await sdk.wait_for_block(block, timeout=timeout)
        except TimeoutError:
            msg = f"the chain did not reach block {block} in {timeout:.0f} s"
            raise ChainError(msg) from None
        return int(header.number)


class SdkResult(Protocol):
    """The part of the SDK's ExtrinsicResult that a commitment reads."""

    success: bool
    message: str


class SdkHeader(Protocol):
    """The part of a block header the validator reads."""

    number: int


class SdkClient(Protocol):
    """The async SDK calls `SdkChain` makes."""

    async def block(self) -> int:
        """Return the newest block number."""
        ...

    async def block_time(self) -> float:
        """Return the seconds per block."""
        ...

    async def wait_for_block(
        self,
        block: int | None = None,
        *,
        timeout: float | None = None,  # noqa: ASYNC109 - the SDK's own signature
    ) -> SdkHeader:
        """Wait for a block; raise TimeoutError after `timeout` seconds."""
        ...

    async def query(
        self, item: object, params: list[object] | None = None, *, block: int | None = None
    ) -> object:
        """Return a decoded storage value."""
        ...

    async def submit_call(self, call: object, wallet: object, **kwargs: object) -> SdkResult:
        """Sign and submit a raw call."""
        ...
