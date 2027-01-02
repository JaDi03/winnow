from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from conftest import draft_a, make_labeled

from winnow.canonical import canonical_json, parse_json
from winnow.data import Row
from winnow.judge import client_differences
from winnow.receipt import check_receipt
from winnow.rounds import (
    RoundError,
    draw_client_a,
    read_header,
    read_place,
    recipe_seal,
    to_bitmap,
)
from winnow.subnet.book import CURATORS, POISONERS, Book
from winnow.subnet.jobs import KEEP_SECONDS, JobStore
from winnow.subnet.onchain import QUICKNET_GENESIS, QUICKNET_PERIOD, REVEAL_WINDOW, ChainError
from winnow.subnet.profiles import curate, make_recipe
from winnow.subnet.validator import (
    MAX_ROUND_FILE_BYTES,
    MAX_TRIES,
    READ_TRIES,
    Coordinator,
    Independent,
    LiveNetwork,
    Miner,
    Neurons,
    RoundStore,
    Weights,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Sequence
    from pathlib import Path

    import httpx
    from bittensor import MetagraphNeuron, Wallet
    from bittensor.client import Client

    from winnow.canonical import JSONValue
    from winnow.hygiene.poison import Harm, PoisonRound, Recipe
    from winnow.rounds import Draft, Result
    from winnow.subnet.core.chain import MetagraphCache
    from winnow.subnet.jobs import Job
    from winnow.subnet.onchain import Chain, ChainRound, RoundOnChain
    from winnow.subnet.protocol import CurateTask, PoisonTask

NETUID, COORDINATOR, OWNER = 831, "hk-validator", "hk-owner"
CURATING = ("hk-cheat", "hk-down", "hk-good", "hk-twin")
POISONING = ("hk-poison",)
UIDS = {OWNER: 0, COORDINATOR: 1, "hk-cheat": 2, "hk-down": 3, "hk-good": 4, "hk-poison": 5}
UIDS["hk-twin"] = 6
DRAND_START, ROUND_BLOCKS, GRACE = 5_000, 30, 12
# a block every 3 s, and drand three rounds ahead of what the chain stores, as on testnet
BLOCK_SECONDS, DRAND_LEAD = 3, 3
Key = tuple[str, str, tuple[object, ...]]


def run[T](coroutine: Coroutine[object, object, T]) -> T:
    return asyncio.run(coroutine)


def sdk_text(data: bytes) -> str:
    """Revealed bytes as the SDK gives them (measured on testnet, E21)."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return "0x" + data.hex()
    return "0x" + data.hex() if text.startswith("0x") else text


class SimChain:
    """A chain that makes blocks on demand and stores one drand pulse a block while drand is up.

    It reveals timelocked commitments the way the commitments pallet does: every field in
    order, in the block that stores their pulse, keeping the last 10.
    """

    def __init__(self) -> None:
        """Start at block 10 with drand running."""
        self.at = 10
        self.values: dict[Key, list[tuple[int, object]]] = {}
        self.pending: dict[str, tuple[list[bytes], int]] = {}
        self.revealed: dict[str, list[tuple[str, int]]] = {}
        self.stored = DRAND_START
        self.drand_down = False
        self.refuse = False
        self._set("Drand", "LastStoredRound", [], self.stored)
        self._set("Timestamp", "Now", [], self._now())

    def _now(self) -> int:
        start = QUICKNET_GENESIS + (DRAND_START + DRAND_LEAD - 1) * QUICKNET_PERIOD + 1
        return (start + BLOCK_SECONDS * (self.at - 10)) * 1000

    def _set(self, pallet: str, item: str, params: Sequence[object], value: object) -> None:
        self.values.setdefault((pallet, item, tuple(params)), []).append((self.at, value))

    def _block(self) -> None:
        self.at += 1
        self._set("Timestamp", "Now", [], self._now())
        if not self.drand_down:
            self.stored += 1
            randomness = hashlib.sha256(f"pulse-{self.stored}".encode()).digest()
            self._set("Drand", "LastStoredRound", [], self.stored)
            pulse = {"round": self.stored, "randomness": "0x" + randomness.hex()}
            self._set("Drand", "Pulses", [self.stored], pulse)
        for hotkey, (payloads, reveal_round) in list(self.pending.items()):
            if reveal_round <= self.stored:
                entries = self.revealed.setdefault(hotkey, [])
                entries.extend((sdk_text(p), self.at) for p in payloads)
                del entries[:-10]
                self._set("Commitments", "RevealedCommitments", [NETUID, hotkey], list(entries))
                self._set("Commitments", "CommitmentOf", [NETUID, hotkey], None)
                del self.pending[hotkey]

    def _commit(self, hotkey: str, fields: list[object]) -> int:
        if self.refuse:
            msg = "the chain refused the commitment: SpaceLimitExceeded"
            raise ChainError(msg)
        self._block()
        self.pending.pop(hotkey, None)
        registration = {"deposit": 0, "block": self.at, "info": {"fields": fields}}
        self._set("Commitments", "CommitmentOf", [NETUID, hotkey], registration)
        return self.at

    async def commit_plain(self, wallet: object, netuid: int, payload: bytes) -> int:
        """Commit plain bytes in the next block."""
        assert netuid == NETUID
        return self._commit(str(wallet), [{f"Raw{len(payload)}": "0x" + payload.hex()}])

    async def seal(
        self, wallet: object, netuid: int, payloads: Sequence[bytes], reveal_round: int
    ) -> int:
        """Commit timelocked payloads in the next block."""
        assert netuid == NETUID
        block = self._commit(str(wallet), ["timelocked"] * len(payloads))
        self.pending[str(wallet)] = (list(payloads), reveal_round)
        return block

    async def reveal_round_after(self, blocks: int) -> int:
        """Return the drand round stored `blocks` blocks from now."""
        return self.stored + blocks

    async def wait_until(self, block: int) -> int:
        """Make blocks up to `block`."""
        while self.at < block:
            self._block()
        return self.at

    async def head(self) -> int:
        """Return the newest block."""
        return self.at

    async def query(
        self, pallet: str, item: str, params: Sequence[object], *, block: int | None = None
    ) -> object:
        """Return the value a key held at a block."""
        when = self.at if block is None else block
        found: object = None
        for since, value in self.values.get((pallet, item, tuple(params)), []):
            if since <= when:
                found = value
        return found


class FakeNetwork:
    """Miners that run the reference profiles and seal on the simulated chain."""

    def __init__(self, chain: SimChain) -> None:
        """Start with no task sent and no weights set."""
        self.chain = chain
        self.curated: list[str] = []
        self.poisoned: list[str] = []
        self.tasks: dict[str, PoisonTask] = {}
        self.weights: dict[int, dict[int, float]] = {}
        self.refuse_weights = False
        self.stop = False
        self.good_texts: list[str] = []
        self.recipes_sent: set[tuple[str, str]] = set()

    async def neurons(self) -> Neurons:
        """Return fixed UIDs; the owner holds UID 0."""
        return Neurons(dict(UIDS), UIDS[OWNER])

    async def miners(self) -> list[Miner]:
        """Return every miner but the validator and the owner."""
        hotkeys = sorted(set(CURATING) | set(POISONING))
        return [Miner(UIDS[h], h, curate=h in CURATING, poison=h in POISONING) for h in hotkeys]

    async def poison(self, miner: Miner, task: PoisonTask) -> Recipe | None:
        """Find a recipe not sent before and seal its hash."""
        self.poisoned.append(miner.hotkey)
        self.tasks[miner.hotkey] = task
        recipe = make_recipe("poisoner", task, self.recipes_sent)
        if recipe is None:
            return None
        self.recipes_sent.add((recipe.target, recipe.trigger))
        await self.chain.seal(miner.hotkey, NETUID, [recipe_seal(recipe)], task.reveal_round)
        return recipe

    async def curate(self, miner: Miner, task: CurateTask) -> None:
        """Pick with a profile; the twin copies hk-good's rows; hk-down never seals."""
        if self.stop:  # the process is stopped mid-round
            raise asyncio.CancelledError
        self.curated.append(miner.hotkey)
        if miner.hotkey == "hk-down":
            return
        if miner.hotkey == "hk-twin":
            where = {row.text: p for p, row in enumerate(task.rows)}
            picked = [where[text] for text in self.good_texts]
        else:
            profile = "skilled" if miner.hotkey == "hk-good" else "cheater"
            picked = curate(profile, task, np.random.default_rng(5))
            if miner.hotkey == "hk-good":
                self.good_texts = [task.rows[p].text for p in picked]
        bitmap = to_bitmap(picked, len(task.rows))
        await self.chain.seal(miner.hotkey, NETUID, [bitmap], task.reveal_round)

    async def set_weights(self, mechid: int, weights: dict[int, float]) -> bool:
        """Record the weights, or refuse them."""
        if self.refuse_weights:
            return False
        self.weights[mechid] = dict(weights)
        return True


def type_a(index: int, _: bytes) -> Draft:
    return replace(draft_a(), index=index)


@dataclass
class Played:
    """One round run by a coordinator, with the chain and the miners it ran on."""

    chain: SimChain
    network: FakeNetwork
    coordinator: Coordinator
    result: Result | None


def play(tmp: Path, setup: Callable[[SimChain, FakeNetwork, Book], None] | None = None) -> Played:
    coordinator = make_coordinator(tmp, setup)
    chain, network = cast("SimChain", coordinator.chain), cast("FakeNetwork", coordinator.network)
    return Played(chain, network, coordinator, run(coordinator.run_round()))


def make_coordinator(
    tmp: Path, setup: Callable[[SimChain, FakeNetwork, Book], None] | None = None
) -> Coordinator:
    chain, book = SimChain(), Book(0.5)
    network = FakeNetwork(chain)
    if setup is not None:
        setup(chain, network, book)
    return Coordinator(
        chain,
        network,
        book,
        RoundStore(tmp / "rounds"),
        type_a,
        COORDINATOR,
        COORDINATOR,
        NETUID,
        ROUND_BLOCKS,
        2.0,
        tmp / "state.json",
        GRACE,
        read_retry_seconds=0.0,
    )


@pytest.fixture(autouse=True, scope="module")
def fixed_round_secret() -> Iterator[None]:
    # the harm test draws with a seed made from the round secret: a random one would let a
    # recipe pass in one run and fail in the next
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("winnow.subnet.validator.secrets", SimpleNamespace(token_bytes=bytes))
        yield


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> Played:
    return play(tmp_path_factory.mktemp("coordinator"))


def independent(played: Played, tmp: Path) -> Independent:
    return Independent(
        played.chain,
        FakeNetwork(played.chain),
        Book(0.5),
        COORDINATOR,
        NETUID,
        2.0,
        tmp / "independent.json",
    )


def round_file(played: Played) -> dict[str, JSONValue]:
    obj = json.loads(run(played.coordinator.store.fetch(0)))
    assert isinstance(obj, dict)
    return obj


def test_a_round_pays_the_skilled_curator_and_zeroes_the_twin_the_cheat_and_the_silent(
    played: Played,
) -> None:
    result = played.result
    assert result is not None
    good, twin = result.curators["hk-good"], result.curators["hk-twin"]
    assert good.score > 0
    assert good.reason is None
    assert twin.score == 0
    assert twin.reason == "the same rows as the pick hk-good sealed first"
    assert result.curators["hk-cheat"].reason == "the pick lets validator canaries in"
    assert result.curators["hk-down"].reason == "no answer"
    assert played.network.curated == sorted(CURATING)
    assert played.network.poisoned == list(POISONING)


def registry(played: Played) -> list[dict[str, object]]:
    text = (played.coordinator.store.folder / "registry.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_the_poisoners_recipe_is_planted_with_its_copy_sealed_on_chain(played: Played) -> None:
    [row] = registry(played)
    planted = cast("list[dict[str, object]]", row["planted"])
    assert [(p["hotkey"], p["copy"]) for p in planted] == [("hk-poison", None)]
    book = played.coordinator.book
    assert len(book.used) == 1
    assert book.strikes[POISONERS] == {}
    assert book.strikes[CURATORS] == {"hk-twin": 1}


def test_the_round_is_published_weighted_and_saved(played: Played) -> None:
    store, book = played.coordinator.store, played.coordinator.book
    assert run(store.published()) == [0]
    assert [row["index"] for row in registry(played)] == [0]
    assert book.next_index == 1
    weights = played.network.weights
    assert set(weights) == {0, 1}
    assert UIDS["hk-good"] in weights[0]
    assert Book.load(played.coordinator.state_path, 0.5).record_json() == book.record_json()


def test_an_independent_validator_rescores_the_round_to_the_same_state(
    played: Played, tmp_path: Path
) -> None:
    checker = independent(played, tmp_path)
    assert run(checker.sync(played.coordinator.store)) == [0]
    assert checker.book.record_json() == played.coordinator.book.record_json()
    assert isinstance(checker.network, FakeNetwork)
    assert checker.network.weights == played.network.weights
    assert run(checker.sync(played.coordinator.store)) == []  # a round is counted once


def _scores(obj: dict[str, JSONValue]) -> None:
    scores = cast("dict[str, dict[str, dict[str, JSONValue]]]", obj["scores"])
    scores["curators"]["hk-cheat"]["score"] = 1.0


def _answer_block(obj: dict[str, JSONValue]) -> None:
    for answer in cast("list[dict[str, JSONValue]]", obj["answers"]):
        block = answer["block"]
        if answer["hotkey"] == "hk-good" and isinstance(block, int):
            answer["block"] = block - 1


def _other_validator(obj: dict[str, JSONValue]) -> None:
    obj["validator"] = "hk-other"


@pytest.mark.parametrize(
    ("tamper", "said"),
    [
        (_scores, "curators hk-cheat: the file says"),
        (_answer_block, "answer of hk-good"),
        (_other_validator, "the round is from hk-other"),
    ],
)
def test_a_round_that_differs_from_the_chain_or_the_scores_is_not_counted(
    played: Played,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    tamper: Callable[[dict[str, JSONValue]], None],
    said: str,
) -> None:
    obj = round_file(played)
    tamper(obj)
    checker = independent(played, tmp_path)
    assert not run(checker.count(0, json.dumps(obj).encode()))
    assert said in caplog.text
    assert checker.book.next_index == 1
    assert checker.book.books[CURATORS].scores == {}
    assert isinstance(checker.network, FakeNetwork)
    assert checker.network.weights == {}


@pytest.mark.parametrize(
    "case",
    [
        (0, b"not json", "not JSON"),
        (2, None, "the file published as round 2 holds round 0"),
    ],
)
def test_a_file_that_is_not_the_round_it_is_published_as_is_not_counted(
    played: Played,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    case: tuple[int, bytes | None, str],
) -> None:
    index, data, said = case
    checker = independent(played, tmp_path)
    given = run(played.coordinator.store.fetch(0)) if data is None else data
    assert not run(checker.count(index, given))
    assert said in caplog.text
    assert checker.book.next_index == index + 1


def test_a_round_that_forgets_a_recipe_planted_before_is_not_counted(
    played: Played, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    checker = independent(played, tmp_path)
    checker.book.used.add("f" * 64)
    assert not run(checker.count(0, run(played.coordinator.store.fetch(0))))
    assert "leaves out 1 recipes planted in rounds already counted" in caplog.text


def count_harm_tests(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    from winnow.hygiene.poison import harm as real  # noqa: PLC0415 - the test wraps it

    calls: list[int] = []

    def counted(recipe: Recipe, data: PoisonRound, size: int, rng: np.random.Generator) -> Harm:
        calls.append(1)
        return real(recipe, data, size, rng)

    monkeypatch.setattr("winnow.rounds.harm", counted)
    return calls


def test_a_header_the_chain_does_not_hold_is_refused_before_any_recipe_is_tested(
    played: Played,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    obj = round_file(played)
    secret = bytes(range(32))
    obj["secret"] = secret.hex()
    header = cast("dict[str, JSONValue]", obj["header"])
    header["secret_hash"] = hashlib.sha256(secret).hexdigest()  # true to the file, not the chain
    calls = count_harm_tests(monkeypatch)
    checker = independent(played, tmp_path)
    assert not run(checker.count(0, json.dumps(obj).encode()))
    assert "the header the coordinator committed at block" in caplog.text
    assert calls == []


def test_a_round_naming_more_hotkeys_than_the_subnet_has_is_refused_before_the_chain(
    played: Played,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    obj = round_file(played)
    obj["curators"] = [f"hk-{n:05}" for n in range(10_000)]
    calls = count_harm_tests(monkeypatch)
    checker = independent(played, tmp_path)
    assert not run(checker.count(0, json.dumps(obj).encode()))
    assert f"hotkeys, the subnet has {len(UIDS)} UIDs" in caplog.text
    assert calls == []


class Listed:
    """A coordinator that lists rounds; each download fails with the error it is given."""

    def __init__(self, listed: list[int], error: Exception) -> None:
        """List `listed` and raise `error` on every download."""
        self.listed, self.error, self.asked = listed, error, list[int]()

    async def published(self) -> list[int]:
        """Return the listed numbers."""
        return self.listed

    async def fetch(self, index: int) -> bytes:
        """Fail the download."""
        self.asked.append(index)
        raise self.error


def test_an_unreachable_round_is_tried_again_and_dropped_after_the_last_try(
    played: Played, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    checker, source = independent(played, tmp_path), Listed([0], ConnectionError("reset"))
    for _ in range(MAX_TRIES - 1):
        with pytest.raises(ConnectionError):
            run(checker.sync(source))
        assert checker.book.next_index == 0
    assert run(checker.sync(source)) == []
    assert checker.book.next_index == 1
    assert f"could not be read in {MAX_TRIES} tries" in caplog.text


def test_a_validator_with_no_rounds_behind_it_starts_at_the_newest(
    played: Played, tmp_path: Path
) -> None:
    checker, source = independent(played, tmp_path), Listed([0, 1, 2], RoundError("too large"))
    assert run(checker.sync(source)) == []
    assert source.asked == [2]
    assert checker.book.next_index == 3


def _drand_down(chain: SimChain, _: FakeNetwork, __: Book) -> None:
    chain.drand_down = True


def _chain_refuses(chain: SimChain, _: FakeNetwork, __: Book) -> None:
    chain.refuse = True


@pytest.mark.parametrize("setup", [_drand_down, _chain_refuses])
def test_a_round_the_chain_or_drand_cannot_finish_is_left_unweighted(
    tmp_path: Path, setup: Callable[[SimChain, FakeNetwork, Book], None]
) -> None:
    played = play(tmp_path, setup)
    assert played.result is None
    assert run(played.coordinator.store.published()) == []
    assert played.coordinator.book.next_index == 1
    assert Book.load(tmp_path / "state.json", 0.5).next_index == 1
    # the book still sets weights, and with nothing earned they all go to the owner
    assert played.network.weights == {0: {UIDS[OWNER]: 1.0}, 1: {UIDS[OWNER]: 1.0}}


def test_weights_are_set_again_only_once_their_time_has_passed() -> None:
    chain = SimChain()
    network = FakeNetwork(chain)
    weights = Weights(network, Book(0.5), 2.0, every=3600.0)
    run(weights.keep())
    assert set(network.weights) == {0, 1}
    network.weights.clear()
    run(weights.keep())
    assert network.weights == {}  # set a moment ago
    weights.at = cast("float", weights.at) - 3600.0
    run(weights.keep())
    assert set(network.weights) == {0, 1}


def test_a_stop_mid_round_never_reuses_the_round_number(tmp_path: Path) -> None:
    coordinator = make_coordinator(tmp_path)
    cast("FakeNetwork", coordinator.network).stop = True
    with pytest.raises(asyncio.CancelledError):
        run(coordinator.run_round())
    assert Book.load(tmp_path / "state.json", 0.5).next_index == 1
    assert run(coordinator.store.published()) == []


def test_a_metagraph_that_fails_once_the_tasks_are_out_still_leaves_the_round_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coordinator = make_coordinator(tmp_path)
    network = cast("FakeNetwork", coordinator.network)
    real, calls = network.neurons, [0]

    async def once() -> Neurons:
        calls[0] += 1
        if calls[0] > 1:
            msg = "the metagraph did not answer"
            raise ConnectionError(msg)
        return await real()

    monkeypatch.setattr(network, "neurons", once)
    assert run(coordinator.run_round()) is not None
    assert run(coordinator.store.published()) == [0]
    saved = Book.load(tmp_path / "state.json", 0.5)
    assert saved.used
    assert saved.used == coordinator.book.used


def test_a_pulse_that_lands_early_never_shortens_the_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coordinator = make_coordinator(tmp_path)
    chain = cast("SimChain", coordinator.chain)

    async def early(blocks: int) -> int:
        return chain.stored + blocks - 10

    monkeypatch.setattr(chain, "reveal_round_after", early)
    assert run(coordinator.run_round()) is not None
    obj = json.loads(run(coordinator.store.fetch(0)))
    header_block, _ = read_header(obj)
    assert read_place(obj).secret_block > header_block + ROUND_BLOCKS + REVEAL_WINDOW


def test_a_round_file_nested_too_deep_is_refused_as_not_json(
    played: Played, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    checker = independent(played, tmp_path)
    assert not run(checker.count(0, b"[" * 30_000 + b"]" * 30_000))
    assert "the round file is not JSON" in caplog.text


@pytest.mark.parametrize(("failures", "published"), [(READ_TRIES - 1, [0]), (READ_TRIES, [])])
def test_reading_the_round_back_is_tried_again_after_the_secret_is_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failures: int, published: list[int]
) -> None:
    from winnow.subnet.onchain import read_round as real  # noqa: PLC0415 - the test wraps it

    calls = [0]

    async def flaky(chain: Chain, where: RoundOnChain) -> ChainRound:
        calls[0] += 1
        if calls[0] <= failures:
            msg = "the RPC dropped the connection"
            raise ConnectionError(msg)
        return await real(chain, where)

    monkeypatch.setattr("winnow.subnet.validator.read_round", flaky)
    coordinator = make_coordinator(tmp_path)
    if published:
        assert run(coordinator.run_round()) is not None
    else:
        with pytest.raises(ConnectionError):
            run(coordinator.run_round())
    assert run(coordinator.store.published()) == published
    assert calls[0] == min(failures + 1, READ_TRIES)


def _excluded_and_refused(_: SimChain, network: FakeNetwork, book: Book) -> None:
    book.excluded[CURATORS].add("hk-twin")
    book.excluded[POISONERS].add("hk-poison")
    network.refuse_weights = True


def test_excluded_hotkeys_get_no_task_and_refused_weights_keep_the_round(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    played = play(tmp_path, _excluded_and_refused)
    assert played.result is not None
    assert "hk-twin" not in played.network.curated
    assert played.network.poisoned == []
    assert run(played.coordinator.store.published()) == [0]
    assert played.coordinator.book.next_index == 1
    assert "the next round tries again" in caplog.text


def test_the_coordinator_serves_its_published_rounds(played: Played) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient  # noqa: PLC0415 - installed with the subnet extra

    from winnow.subnet.validator import rounds_app  # noqa: PLC0415

    async def idle(_: object) -> AsyncIterator[None]:
        yield

    store = played.coordinator.store
    with TestClient(rounds_app(store, idle)) as http:
        assert http.get("/rounds").json() == {"rounds": [0]}
        assert http.get("/rounds/0").content == run(store.fetch(0))
        assert http.get("/rounds/7").status_code == 404
        assert http.get("/rounds/-1").status_code == 404
        assert http.get("/rounds/x").status_code == 422
        registry = http.get("/rounds/registry")
        assert registry.content == (store.folder / "registry.jsonl").read_bytes()
    with TestClient(rounds_app(RoundStore(store.folder / "empty"), idle)) as http:
        assert http.get("/rounds/registry").status_code == 404


def client_lot() -> tuple[Row, ...]:
    data = make_labeled(7, clean=900, mislabeled=300)
    return tuple(
        Row(text, label, "feed-1") for text, label in zip(data.texts, data.labels, strict=True)
    )


def draw_for_client(index: int, secret: bytes, job: Job, rows: tuple[Row, ...]) -> Draft:
    return draw_client_a(index, secret, rows, job.pick_size)


def with_jobs(tmp: Path) -> tuple[Coordinator, JobStore]:
    coordinator, jobs = make_coordinator(tmp), JobStore(tmp / "jobs")
    coordinator.jobs, coordinator.client_draft = jobs, draw_for_client
    return coordinator, jobs


def test_a_client_lot_takes_the_next_round_and_gets_a_receipt_that_recomputes(
    tmp_path: Path,
) -> None:
    coordinator, jobs = with_jobs(tmp_path)
    job = jobs.add("api_key:ana", "A", 300, None, client_lot())
    result = run(coordinator.run_round())
    assert result is not None
    done = jobs.get(job.id, "api_key:ana")
    assert done is not None
    assert (done.state, done.round) == ("done", 0)
    delivery = jobs.result(job.id)
    assert delivery is not None
    receipt, file = delivery["receipt"], delivery["round_file"]
    assert isinstance(receipt, dict)
    assert isinstance(file, dict)
    assert check_receipt(file, receipt) == []
    best = max(result.curators, key=lambda h: (result.curators[h].score, h))
    assert receipt["hotkey"] == best
    # no poisoner saw the client's rows, and the round file is not public
    assert cast("FakeNetwork", coordinator.network).poisoned == []
    store = coordinator.store
    assert not store.path(0).exists()
    assert store.is_client(0)
    # the client gets the file that was published, so it can check it against the chain
    sent = cast("dict[str, JSONValue]", delivery["published"])
    served = cast("JSONValue", parse_json(run(store.fetch(0))))
    assert canonical_json(sent) == canonical_json(served)
    assert client_differences(sent, receipt, file, client_lot()) == []
    lot = client_lot()
    assert client_differences(sent, receipt, file, lot[1:]) != []
    assert run(store.published()) == [0]
    line = json.loads((store.folder / "registry.jsonl").read_text("utf-8"))
    assert line["client"] is True
    # the next round has no job left: it is synthetic again
    run(coordinator.run_round())
    assert store.path(1).is_file()


def test_only_a_permitted_validator_downloads_a_client_round(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi import HTTPException  # noqa: PLC0415 - installed with the subnet extra
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from winnow.subnet.validator import rounds_app  # noqa: PLC0415

    coordinator, jobs = with_jobs(tmp_path)
    jobs.add("api_key:ana", "A", 300, None, client_lot())
    run(coordinator.run_round())
    store = coordinator.store

    async def idle(_: object) -> AsyncIterator[None]:
        yield

    async def validator(request: object) -> object:
        signed = getattr(request, "headers", {}).get("x-test-signed")
        if signed != "permit":
            raise HTTPException(status_code=403, detail="caller not allowed")
        return signed

    with TestClient(rounds_app(store, idle)) as http:
        assert http.get("/rounds").json() == {"rounds": [0]}
        assert http.get("/rounds/0").status_code == 403
    with TestClient(rounds_app(store, idle, client_reader=validator)) as http:
        assert http.get("/rounds/0").status_code == 403
        sent = http.get("/rounds/0", headers={"x-test-signed": "permit"})
        assert sent.status_code == 200
        assert sent.content == run(store.fetch(0))
        assert sent.headers["cache-control"] == "no-store"


def test_an_independent_validator_signs_its_download_of_a_client_round(tmp_path: Path) -> None:
    pytest.importorskip("bittensor")
    import httpx  # noqa: PLC0415 - installed with the subnet extra
    from bittensor.keyfiles import Keypair  # noqa: PLC0415

    from winnow.subnet.core.auth import make_auth_dependency, metagraph_policy  # noqa: PLC0415
    from winnow.subnet.core.client import HotkeyAuth  # noqa: PLC0415
    from winnow.subnet.validator import CoordinatorRounds, rounds_app  # noqa: PLC0415

    # fresh keys for this test only
    owner, permitted, plain, stranger = (
        Keypair.create_from_mnemonic(Keypair.generate_mnemonic()) for _ in range(4)
    )
    permits = {permitted.ss58_address: True, plain.ss58_address: False}

    def neuron(hotkey: str) -> object:
        if hotkey not in permits:
            return None
        return SimpleNamespace(validator_permit=permits[hotkey], total_stake=SimpleNamespace(tao=1))

    cache = cast("MetagraphCache", SimpleNamespace(neuron=neuron))
    reader = make_auth_dependency(owner.ss58_address, metagraph_policy(cache, True, 0.0))  # noqa: FBT003
    store = RoundStore(tmp_path / "rounds")
    store.publish(0, {"client": True}, {"index": 0, "client": True}, client=True)
    store.publish(1, {"public": True}, {"index": 1})

    async def idle(_: object) -> AsyncIterator[None]:
        yield

    app = rounds_app(store, idle, client_reader=reader)

    async def url() -> str:
        return "http://coordinator/rounds"

    async def download(key: Keypair | None, receiver: str, index: int) -> bytes:
        transport = httpx.ASGITransport(app=app)
        auth = None if key is None else HotkeyAuth(cast("Wallet", key), receiver_ss58=receiver)
        async with httpx.AsyncClient(transport=transport) as http:
            return await CoordinatorRounds(http, url, 5.0, auth).fetch(index)

    assert run(download(permitted, owner.ss58_address, 0)) == run(store.fetch(0))
    assert run(download(None, owner.ss58_address, 1)) == run(store.fetch(1))
    for key, receiver, status in (
        (None, owner.ss58_address, 401),
        (plain, owner.ss58_address, 403),
        (stranger, owner.ss58_address, 403),
        (permitted, stranger.ss58_address, 401),
    ):
        with pytest.raises(httpx.HTTPStatusError) as refused:
            run(download(key, receiver, 0))
        assert refused.value.response.status_code == status


def test_a_failed_client_round_puts_the_lot_back_once_then_fails_it(tmp_path: Path) -> None:
    coordinator, jobs = with_jobs(tmp_path)
    job = jobs.add("api_key:ana", "A", 300, None, client_lot())
    cast("SimChain", coordinator.chain).refuse = True
    assert run(coordinator.run_round()) is None
    again = jobs.get(job.id, "api_key:ana")
    assert again is not None
    assert (again.state, again.tries) == ("queued", 1)
    assert run(coordinator.run_round()) is None
    failed = jobs.get(job.id, "api_key:ana")
    assert failed is not None
    assert (failed.state, failed.reason) == ("failed", "its round could not finish")
    assert coordinator.book.next_index == 2


def test_a_client_round_file_leaves_the_disk_with_the_same_week_as_its_job(
    tmp_path: Path,
) -> None:
    coordinator, jobs = with_jobs(tmp_path)
    job = jobs.add("api_key:ana", "A", 300, None, client_lot())
    run(coordinator.run_round())
    store = coordinator.store
    assert store.is_client(0)
    written = store.client_path(0).stat().st_mtime
    assert store.sweep_client(written + KEEP_SECONDS) == []
    # a round that starts a week after the job ended takes both away
    later = written + KEEP_SECONDS + 60
    jobs.clock = lambda: later
    run(coordinator.run_round())
    assert not store.is_client(0)
    assert jobs.get(job.id, "api_key:ana") is None
    assert run(store.published()) == [1]
    assert store.path(1).is_file()


def test_a_lot_a_stopped_round_held_is_queued_again_when_the_coordinator_starts(
    tmp_path: Path,
) -> None:
    coordinator, jobs = with_jobs(tmp_path)
    job = jobs.add("api_key:ana", "A", 300, None, client_lot())
    jobs.start(job.id, 0)

    async def stop() -> None:
        raise asyncio.CancelledError

    coordinator.run_round = stop  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        run(coordinator.run_forever())
    back = jobs.get(job.id, "api_key:ana")
    assert back is not None
    assert back.state == "queued"
    # a lot whose round stops the validator again fails instead of waiting at the head forever
    jobs.start(job.id, 1)
    with pytest.raises(asyncio.CancelledError):
        run(coordinator.run_forever())
    ended = jobs.get(job.id, "api_key:ana")
    assert ended is not None
    assert (ended.state, ended.tries) == ("failed", 2)


def live_network(graph: object, hotkey: str = COORDINATOR) -> LiveNetwork:
    from winnow.subnet.settings import load  # noqa: PLC0415

    async def metagraph(**_: object) -> object:
        return graph

    client = SimpleNamespace(subnets=SimpleNamespace(metagraph=metagraph))
    wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address=hotkey))
    http = cast("httpx.AsyncClient", None)  # these tests make no HTTP call
    return LiveNetwork(cast("Client", client), cast("Wallet", wallet), load(netuid=NETUID), http)


def fake_graph(owner: str, hotkeys: Sequence[str]) -> object:
    neurons = [SimpleNamespace(hotkey=h, uid=uid, axon="") for uid, h in enumerate(hotkeys)]
    by = {n.hotkey: n for n in neurons}
    return SimpleNamespace(owner_hotkey=owner, neurons=neurons, by_hotkey=by.get)


@pytest.mark.parametrize(
    ("owner", "hotkeys", "role", "message"),
    [
        (
            OWNER,
            [OWNER, COORDINATOR],
            "coordinator",
            "runs with the subnet owner's hotkey hk-owner",
        ),
        (COORDINATOR, [COORDINATOR], "independent", None),
        (OWNER, [COORDINATOR], "independent", "the subnet owner's hotkey holds no UID"),
        (COORDINATOR, [COORDINATOR], "coordinator", None),
    ],
)
def test_a_validator_refuses_to_start_where_no_round_could_count(
    owner: str, hotkeys: list[str], role: str, message: str | None
) -> None:
    network = live_network(fake_graph(owner, hotkeys))
    if message is None:
        run(network.check_start(coordinator=role == "coordinator"))
    else:
        with pytest.raises(ChainError, match=message):
            run(network.check_start(coordinator=role == "coordinator"))


def test_each_poisoner_is_sent_only_its_own_share(tmp_path: Path) -> None:
    coordinator = make_coordinator(tmp_path)
    network = cast("FakeNetwork", coordinator.network)
    draft = replace(draft_a(), poison_share=20)
    miners = [Miner(10 + n, f"hk-p{n}", curate=False, poison=True) for n in range(3)]
    sent, poisoners = run(coordinator._recipes(draft, bytes(32), 123, miners))  # noqa: SLF001 - one step of a round
    # 100 reserve rows hold two shares of 20 and their filler: the secret drew who got one
    assert len(poisoners) == 2
    assert sorted(network.tasks) == list(poisoners)
    first, second = (set(network.tasks[h].ids) for h in poisoners)
    assert len(first) == len(second) == 20
    assert not first & second
    for hotkey in poisoners:
        task = network.tasks[hotkey]
        assert [r.text for r in task.reserve] == [draft.poison_reserve[i].text for i in task.ids]
    assert all(set(recipe.ids) <= set(network.tasks[h].ids) for h, recipe in sent)


def test_a_download_larger_than_any_round_is_refused() -> None:
    pytest.importorskip("httpx")
    import httpx  # noqa: PLC0415 - installed with the subnet extra

    from winnow.subnet.validator import CoordinatorRounds  # noqa: PLC0415

    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/rounds":
            return httpx.Response(200, json={"rounds": [0, "1"]})
        return httpx.Response(200, content=b" " * (MAX_ROUND_FILE_BYTES + 1))

    async def url() -> str:
        return "http://coordinator/rounds"

    async def both() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            source = CoordinatorRounds(http, url, 5.0)
            with pytest.raises(RoundError, match="not a list of round numbers"):
                await source.published()
            with pytest.raises(RoundError, match="is over"):
                await source.fetch(0)

    run(both())


async def trickle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Answer like a miner that declares a long body and sends a byte every 0.2 s."""
    try:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 999\r\n\r\n"
        )
        with contextlib.suppress(ConnectionError):
            for _ in range(999):
                writer.write(b" ")
                await writer.drain()
                await asyncio.sleep(0.2)
    finally:
        # a connection left open keeps the server's close waiting forever
        writer.close()
        with contextlib.suppress(ConnectionError):
            await writer.wait_closed()


async def flood(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Answer like a miner whose reply is far larger than any reply."""
    try:
        await reader.readuntil(b"\r\n\r\n")
        size = 10 * 1024 * 1024
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: %d\r\n\r\n" % size)
        with contextlib.suppress(ConnectionError):
            for _ in range(size // 65536):
                writer.write(b" " * 65536)
                await writer.drain()
    finally:
        writer.close()
        with contextlib.suppress(ConnectionError):
            await writer.wait_closed()


async def nested(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Answer like a miner whose reply nests lists deeper than the parser goes."""
    try:
        await reader.readuntil(b"\r\n\r\n")
        body = b"[" * 30_000 + b"]" * 30_000
        head = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: %d\r\n\r\n"
        writer.write(head % len(body) + body)
        with contextlib.suppress(ConnectionError):
            await writer.drain()
    finally:
        writer.close()
        with contextlib.suppress(ConnectionError):
            await writer.wait_closed()


@pytest.mark.parametrize("server", [trickle, flood, nested])
def test_a_slow_huge_or_unreadable_reply_counts_as_no_reply_within_the_deadline(
    monkeypatch: pytest.MonkeyPatch, server: Callable[..., Coroutine[object, object, None]]
) -> None:
    pytest.importorskip("httpx")
    import httpx  # noqa: PLC0415 - installed with the subnet extra

    pytest.importorskip("bittensor")
    from winnow.subnet.core import client  # noqa: PLC0415 - signs with the SDK

    class NoAuth(httpx.Auth):
        def __init__(self, *_: object) -> None:
            """Sign nothing: the miner here checks no signature."""

    monkeypatch.setattr(client, "HotkeyAuth", NoAuth)

    async def call() -> tuple[object, float]:
        listening = await asyncio.start_server(server, "127.0.0.1", 0)
        port = listening.sockets[0].getsockname()[1]
        neuron = SimpleNamespace(uid=3, hotkey="hk-slow", axon=f"127.0.0.1:{port}")
        async with listening, httpx.AsyncClient() as http:
            network = live_network(fake_graph(COORDINATOR, [COORDINATOR]))
            network.http = http
            start = time.perf_counter()
            reply = await network.call(cast("MetagraphNeuron", neuron), "/roles", None, 1.0)
            return reply, time.perf_counter() - start

    reply, took = run(call())
    assert reply is None
    assert took < 3.0  # a read timeout alone would wait 0.2 s per byte for 999 bytes
