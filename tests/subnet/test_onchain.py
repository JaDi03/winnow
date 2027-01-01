from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from conftest import (
    CLOSE_BLOCK,
    CLOSE_PULSE,
    COPY_BLOCK,
    HEADER_BLOCK,
    ROUND_SECRET,
    SEED_PULSE,
    SKILLED,
    ZEPHYR,
    close_round,
    draft_a,
)

from winnow.rounds import MAX_POSITIONS, chain_differences, open_round, to_bitmap
from winnow.subnet.onchain import (
    QUICKNET_GENESIS,
    QUICKNET_PERIOD,
    REVEAL_WINDOW,
    SEED_MARGIN_SECONDS,
    ChainError,
    RoundOnChain,
    block_seconds,
    chain_file,
    close_block,
    drand_round_at,
    header_from_payload,
    header_payload,
    read_revealed,
    revealed_bytes,
    seed_pulse,
    seed_round,
)

if TYPE_CHECKING:
    from collections.abc import Coroutine, Sequence

    from winnow.rounds import Closed

NETUID, VALIDATOR = 831, "hk-validator"
SECRET_BLOCK = CLOSE_BLOCK + REVEAL_WINDOW + 1
HEAD = SECRET_BLOCK + 5
Key = tuple[str, str, tuple[object, ...]]


def run[T](coroutine: Coroutine[object, object, T]) -> T:
    return asyncio.run(coroutine)


class FakeChain:
    """Storage values by key, each with the block it holds from; the latest set wins a tie."""

    def __init__(self) -> None:
        """Start empty at the test's newest block."""
        self.at = HEAD
        self.values: dict[Key, list[tuple[int, object]]] = {}

    def set(
        self, pallet: str, item: str, params: Sequence[object], block: int, value: object
    ) -> None:
        """Give a storage key a value from a block on."""
        self.values.setdefault((pallet, item, tuple(params)), []).append((block, value))

    async def head(self) -> int:
        """Return the newest block."""
        return self.at

    async def query(
        self, pallet: str, item: str, params: Sequence[object], *, block: int | None = None
    ) -> object:
        """Return the value a key held at a block."""
        when = self.at if block is None else block
        found: object = None
        history = self.values.get((pallet, item, tuple(params)), [])
        for since, value in sorted(history, key=lambda entry: entry[0]):
            if since <= when:
                found = value
        return found


def registration(block: int, fields: list[object]) -> dict[str, object]:
    return {"deposit": 0, "block": block, "info": {"fields": fields}}


def sdk_text(data: bytes) -> str:
    """Revealed bytes as the SDK gives them (measured on testnet, E21)."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return "0x" + data.hex()
    return "0x" + data.hex() if text.startswith("0x") else text


def pulse_value(number: int, randomness: bytes) -> dict[str, object]:
    return {"round": number, "randomness": "0x" + randomness.hex()}


def put_drand(chain: FakeChain, pulses: Sequence[tuple[int, int, bytes]]) -> None:
    """Each pulse: the first block that stores it, its round and its randomness."""
    for block in range(HEAD + 1):
        stored = [number for since, number, _ in pulses if since <= block]
        chain.set("Drand", "LastStoredRound", [], block, max(stored, default=0))
    for since, number, randomness in pulses:
        chain.set("Drand", "Pulses", [number], since, pulse_value(number, randomness))


def header_time(seed: int) -> int:
    """Return a header block time, in ms, whose seed round is `seed`.

    The round before `seed` came out 11 s after that time, and `seed` comes out 14 s after it.
    """
    return (QUICKNET_GENESIS + (seed - 2) * QUICKNET_PERIOD - 11) * 1000


def write_round(closed: Closed) -> FakeChain:
    """Put on a fake chain what an honest coordinator and its miners leave there."""
    chain = FakeChain()
    chain.set("Timestamp", "Now", [], HEADER_BLOCK, header_time(SEED_PULSE.number))
    key = [NETUID, VALIDATOR]
    header = "0x" + header_payload(closed.sealed.header).hex()
    secret = "0x" + ROUND_SECRET.hex()
    chain.set(
        "Commitments",
        "CommitmentOf",
        key,
        HEADER_BLOCK,
        registration(HEADER_BLOCK, [{"Raw96": header}]),
    )
    chain.set(
        "Commitments",
        "CommitmentOf",
        key,
        SECRET_BLOCK,
        registration(SECRET_BLOCK, [{"Raw32": secret}]),
    )
    put_drand(
        chain,
        [
            (HEADER_BLOCK - 3, SEED_PULSE.number - 1, bytes(32)),
            (HEADER_BLOCK + 2, SEED_PULSE.number, SEED_PULSE.randomness),
            (CLOSE_BLOCK + 1, CLOSE_PULSE.number, CLOSE_PULSE.randomness),
        ],
    )
    reveal = CLOSE_BLOCK + 2
    for hotkey in set(closed.answers) | set(closed.copies):
        sealed: list[tuple[int, bytes]] = []
        if hotkey in closed.answers:
            sealed.append((closed.answers[hotkey].block, closed.answers[hotkey].bitmap))
        if hotkey in closed.copies:
            sealed.append((closed.copies[hotkey].block, closed.copies[hotkey].data))
        block = max(at for at, _ in sealed)
        chain.set(
            "Commitments", "CommitmentOf", [NETUID, hotkey], block, registration(block, ["sealed"])
        )
        chain.set("Commitments", "CommitmentOf", [NETUID, hotkey], reveal, None)
        entries = [(sdk_text(data), reveal) for _, data in sealed]
        chain.set("Commitments", "RevealedCommitments", [NETUID, hotkey], reveal, entries)
    return chain


def honest_round() -> Closed:
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE, [("hk-p", ZEPHYR)])
    return close_round(sealed, {"hk-a": (60, SKILLED), "hk-b": (COPY_BLOCK, SKILLED[:150])})


def where(closed: Closed) -> RoundOnChain:
    return RoundOnChain(
        NETUID,
        VALIDATOR,
        HEADER_BLOCK,
        SECRET_BLOCK,
        CLOSE_PULSE.number,
        closed.curators,
        ("hk-p",),
    )


def test_a_round_read_back_from_the_chain_matches_its_round_file() -> None:
    closed = honest_round()
    found = run(chain_file(write_round(closed), where(closed)))
    assert chain_differences(closed, found) == []
    assert found["close_block"] == CLOSE_BLOCK
    assert found["secret"] == ROUND_SECRET.hex()


def test_the_header_is_96_bytes_of_three_hashes() -> None:
    header = honest_round().sealed.header
    assert header_from_payload(header_payload(header)) == header
    with pytest.raises(ChainError, match="96 bytes, this commitment has 95"):
        header_from_payload(bytes(95))


@pytest.mark.parametrize(
    "data", [b"w1:AAEC", bytes([0xFF, 0xFE, 0x00, 0x80]), b"0xabc", bytes(range(256))]
)
def test_revealed_bytes_come_back_from_the_text_the_sdk_gives(data: bytes) -> None:
    assert revealed_bytes(sdk_text(data)) == data


def test_the_seed_is_the_first_pulse_after_the_header_and_the_close_is_before_the_reveal() -> None:
    chain = write_round(honest_round())
    assert run(seed_pulse(chain, HEADER_BLOCK, HEAD)) == SEED_PULSE
    assert run(close_block(chain, CLOSE_PULSE.number, HEADER_BLOCK, HEAD)) == CLOSE_BLOCK


def test_the_seed_pulse_comes_out_after_the_header_block_and_its_margin() -> None:
    chain = write_round(honest_round())
    header = run(block_seconds(chain, HEADER_BLOCK))
    number = run(seed_round(chain, HEADER_BLOCK))
    published = QUICKNET_GENESIS + (number - 1) * QUICKNET_PERIOD
    before = QUICKNET_GENESIS + (number - 2) * QUICKNET_PERIOD
    assert before <= header + SEED_MARGIN_SECONDS < published


def test_the_quicknet_rounds_are_the_sdks() -> None:
    timelock = pytest.importorskip("bittensor.timelock")
    for seconds in (QUICKNET_GENESIS, 1_798_794_324.001, 1_798_794_336.0, 1_798_778_004.5):
        assert drand_round_at(seconds) == timelock.current_round(at=seconds)


def test_a_seed_pulse_other_than_the_header_times_shows_as_a_difference() -> None:
    closed = honest_round()
    chain = write_round(closed)
    later = SEED_PULSE.number + 1
    chain.set("Timestamp", "Now", [], HEADER_BLOCK, header_time(later))
    chain.set("Drand", "Pulses", [later], HEADER_BLOCK + 3, pulse_value(later, bytes(range(32))))
    for block in range(HEADER_BLOCK + 3, CLOSE_BLOCK + 1):
        chain.set("Drand", "LastStoredRound", [], block, later)
    found = run(chain_file(chain, where(closed)))
    assert any(line.startswith("seed_pulse:") for line in chain_differences(closed, found))


def test_a_header_block_without_a_timestamp_gives_no_seed() -> None:
    chain = write_round(honest_round())
    with pytest.raises(ChainError, match="no timestamp at block 49"):
        run(seed_pulse(chain, HEADER_BLOCK - 1, HEAD))


def test_revealed_commitments_read_in_the_shape_measured_on_testnet() -> None:
    # measured on NetUID 831: a list of (0x-hex text, block) pairs, the bitmap of a
    # 5,525-position view in 691 bytes and a recipe copy in 32, with no length prefix
    bitmap, copy = to_bitmap(range(0, 5_525, 7), 5_525), bytes(range(32))
    assert len(bitmap) == 691
    chain = FakeChain()
    reveal = CLOSE_BLOCK + 2
    chain.set("Commitments", "CommitmentOf", [NETUID, "hk"], 70, registration(70, ["sealed"]))
    entries = [("0x" + bitmap.hex(), reveal), ("0x" + copy.hex(), reveal)]
    chain.set("Commitments", "RevealedCommitments", [NETUID, "hk"], reveal, entries)
    answer = run(read_revealed(chain, NETUID, "hk", CLOSE_BLOCK, last=False))
    sealed_copy = run(read_revealed(chain, NETUID, "hk", CLOSE_BLOCK, last=True))
    assert answer is not None
    assert sealed_copy is not None
    assert (answer.data, sealed_copy.data) == (bitmap, copy)


def test_the_answer_is_the_first_entry_in_the_window_and_the_copy_the_last() -> None:
    chain = FakeChain()
    reveal = CLOSE_BLOCK + 3
    chain.set("Commitments", "CommitmentOf", [NETUID, "hk"], 70, registration(70, ["sealed"]))
    entries = [
        ("old", CLOSE_BLOCK - 100),
        ("answer", reveal),
        ("copy", reveal),
        ("late", CLOSE_BLOCK + REVEAL_WINDOW + 1),
    ]
    end = CLOSE_BLOCK + REVEAL_WINDOW
    chain.set("Commitments", "RevealedCommitments", [NETUID, "hk"], end, entries)
    first = run(read_revealed(chain, NETUID, "hk", CLOSE_BLOCK, last=False))
    last = run(read_revealed(chain, NETUID, "hk", CLOSE_BLOCK, last=True))
    assert first is not None
    assert last is not None
    assert (first.block, first.data, last.data) == (70, b"answer", b"copy")
    assert run(read_revealed(chain, NETUID, "hk-none", CLOSE_BLOCK, last=False)) is None


def test_a_commitment_replaced_after_the_close_shows_its_late_block() -> None:
    closed = honest_round()
    chain = write_round(closed)
    late = CLOSE_BLOCK + 1
    chain.set("Commitments", "CommitmentOf", [NETUID, "hk-a"], late, registration(late, ["sealed"]))
    found = run(chain_file(chain, where(closed)))
    expected = f"answer of hk-a: the chain has block {late}, the round file block 60"
    assert expected in chain_differences(closed, found)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            ("Commitments", "CommitmentOf", [NETUID, VALIDATOR], HEADER_BLOCK, None),
            "has no commitment",
        ),
        (("Drand", "Pulses", [CLOSE_PULSE.number], CLOSE_BLOCK + 1, None), "does not hold drand"),
        (
            (
                "Commitments",
                "CommitmentOf",
                [NETUID, VALIDATOR],
                SECRET_BLOCK,
                registration(SECRET_BLOCK, [{"Raw31": "0x" + bytes(31).hex()}]),
            ),
            "has 32 bytes, this commitment has 31",
        ),
    ],
)
def test_a_round_the_chain_does_not_hold_is_an_error(
    change: tuple[str, str, list[object], int, object], message: str
) -> None:
    closed = honest_round()
    chain = write_round(closed)
    chain.set(*change)
    with pytest.raises(ChainError, match=message):
        run(chain_file(chain, where(closed)))


def test_a_round_read_before_its_reveal_window_ends_is_an_error() -> None:
    closed = honest_round()
    chain = write_round(closed)
    chain.at = CLOSE_BLOCK + REVEAL_WINDOW - 1
    with pytest.raises(ChainError, match="reveal window ends at block"):
        run(chain_file(chain, where(closed)))


# the commitments pallet's MAX_TIMELOCK_COMMITMENT_SIZE_BYTES
SEALED_FIELD_BYTES = 1024


def test_a_full_view_fits_one_sealed_field() -> None:
    pytest.importorskip("bittensor")
    import bittensor as bt  # noqa: PLC0415 - installed with the subnet extra
    from bittensor.intents.commitments import commitment_info  # noqa: PLC0415

    target = bt.timelock.current_round() + 100

    def sealed(size: int) -> int:
        info, _ = commitment_info(bytes(size).hex(), encoding="hex", reveal_round=target)
        return len(info["fields"][0]["TimelockEncrypted"]["encrypted"])

    full = len(to_bitmap([0], MAX_POSITIONS))
    assert sealed(full) <= SEALED_FIELD_BYTES
    assert sealed(full + 1) > SEALED_FIELD_BYTES
