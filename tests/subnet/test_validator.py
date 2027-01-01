from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from conftest import draft_a

from winnow.rounds import RoundError, recipe_seal, to_bitmap
from winnow.subnet.book import CURATORS, POISONERS, Book
from winnow.subnet.onchain import ChainError
from winnow.subnet.profiles import curate, make_recipe
from winnow.subnet.validator import (
    MAX_ROUND_FILE_BYTES,
    MAX_TRIES,
    Coordinator,
    Independent,
    Miner,
    Neurons,
    RoundStore,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine, Sequence
    from pathlib import Path

    from winnow.canonical import JSONValue
    from winnow.hygiene.poison import Recipe
    from winnow.rounds import Draft, Result
    from winnow.subnet.protocol import CurateTask, PoisonTask

NETUID, COORDINATOR, OWNER = 831, "hk-validator", "hk-owner"
CURATING = ("hk-cheat", "hk-down", "hk-good", "hk-twin")
POISONING = ("hk-poison",)
UIDS = {OWNER: 0, COORDINATOR: 1, "hk-cheat": 2, "hk-down": 3, "hk-good": 4, "hk-poison": 5}
UIDS["hk-twin"] = 6
DRAND_START, ROUND_BLOCKS, GRACE = 5_000, 30, 5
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

    def _set(self, pallet: str, item: str, params: Sequence[object], value: object) -> None:
        self.values.setdefault((pallet, item, tuple(params)), []).append((self.at, value))

    def _block(self) -> None:
        self.at += 1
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
        self.weights: dict[int, dict[int, float]] = {}
        self.refuse_weights = False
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
        recipe = make_recipe("poisoner", task, self.recipes_sent)
        if recipe is None:
            return None
        self.recipes_sent.add((recipe.target, recipe.trigger))
        await self.chain.seal(miner.hotkey, NETUID, [recipe_seal(recipe)], task.reveal_round)
        return recipe

    async def curate(self, miner: Miner, task: CurateTask) -> None:
        """Pick with a profile; the twin copies hk-good's rows; hk-down never seals."""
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
    chain, book = SimChain(), Book(0.5)
    network = FakeNetwork(chain)
    if setup is not None:
        setup(chain, network, book)
    coordinator = Coordinator(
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
    )
    return Played(chain, network, coordinator, run(coordinator.run_round()))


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
    assert played.network.weights == {}
    assert played.coordinator.book.next_index == 1
    assert Book.load(tmp_path / "state.json", 0.5).next_index == 1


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
