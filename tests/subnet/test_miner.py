from __future__ import annotations

import asyncio
import socket
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, cast

import pytest

pytest.importorskip("bittensor")

from conftest import ROUND_SECRET, SEED_PULSE, ZEPHYR, draft_a, whole_reserve
from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from winnow.rounds import from_bitmap, open_round, recipe_seal, view
from winnow.subnet.miner import RecipeLog, Sealer, WinnowMiner, Work, add_routes, server
from winnow.subnet.onchain import ChainError
from winnow.subnet.protocol import curate_task, poison_task, read_poison_reply, read_roles
from winnow.subnet.settings import load

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from bittensor import Subtensor, Wallet
    from starlette.types import Message, Scope

    from winnow.subnet.core.chain import MetagraphCache

REVEAL_ROUND = 123


class FakeChain:
    """Records every seal; fails when told to."""

    def __init__(self) -> None:
        """Start with no seals."""
        self.seals: list[tuple[list[bytes], int]] = []
        self.refuse = False

    async def seal(
        self, wallet: object, netuid: int, payloads: Sequence[bytes], reveal_round: int
    ) -> int:
        """Record a seal and return its block."""
        assert (wallet, netuid) == (WALLET, 831)
        if self.refuse:
            msg = "SpaceLimitExceeded"
            raise ChainError(msg)
        self.seals.append((list(payloads), reveal_round))
        return 60 + len(self.seals)


WALLET = object()


OWNER = "hk-owner"


async def allow(x_test_caller: Annotated[str | None, Header()] = None) -> object:
    """Stand in for the starter's btauth/1 check: a marked request passes as that hotkey."""
    if x_test_caller is None:
        raise HTTPException(status_code=401, detail="unsigned")
    return SimpleNamespace(hotkey_ss58=x_test_caller)


SIGNED = {"x-test-caller": OWNER}


def client_for(profile: str, tmp_path: Path, chain: FakeChain) -> TestClient:
    app = FastAPI()
    work = Work(profile, Sealer(lambda: chain, WALLET, 831), RecipeLog(tmp_path / "recipes.json"))
    add_routes(app, allow, work, lambda: OWNER)
    return TestClient(app)


class RecordingClient:
    """Records every call a miner sends to the chain."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls: list[object] = []

    async def execute(self, call: object, _wallet: object) -> SimpleNamespace:
        """Record the call and report it went through."""
        self.calls.append(call)
        return SimpleNamespace(success=True, message="")


def _publishing_miner(axon: str, **settings: object) -> tuple[WinnowMiner, RecordingClient]:
    miner = WinnowMiner.__new__(WinnowMiner)  # no wallet to load: only the publishing step runs
    miner.settings = miner.winnow = load(external_ip="192.0.2.10", netuid=831, **settings)
    neuron = SimpleNamespace(axon=axon)
    miner.cache = cast("MetagraphCache", SimpleNamespace(neuron=lambda _: neuron))
    miner.hotkey, miner.wallet = "hk-miner", cast("Wallet", object())
    client = RecordingClient()
    miner.client = cast("Subtensor", client)
    return miner, client


def test_behind_the_proxy_a_miner_publishes_the_proxy_port() -> None:
    import bittensor as bt  # noqa: PLC0415 - skipped above without the subnet extra

    miner, client = _publishing_miner("192.0.2.10:18091", port=18091, external_port=8091)
    asyncio.run(miner._serve_axon_if_needed())  # noqa: SLF001 - the publishing step alone
    assert client.calls == [bt.ServeAxon(netuid=831, ip="192.0.2.10", port=8091)]


def test_a_miner_already_published_at_its_port_sends_nothing() -> None:
    for axon, settings in (
        ("192.0.2.10:8091", {"port": 18091, "external_port": 8091}),
        ("192.0.2.10:8091", {"port": 8091}),
    ):
        miner, client = _publishing_miner(axon, **settings)
        asyncio.run(miner._serve_axon_if_needed())  # noqa: SLF001 - the publishing step alone
        assert client.calls == []


def test_connections_that_send_nothing_never_keep_the_owner_out(tmp_path: Path) -> None:
    import httpx  # noqa: PLC0415 - installed with the subnet extra

    app = FastAPI()
    work = Work("skilled", Sealer(FakeChain, WALLET, 831), RecipeLog(tmp_path / "recipes.json"))
    add_routes(app, allow, work, lambda: OWNER)

    async def ask() -> int:
        listening = socket.create_server(("127.0.0.1", 0))
        port = listening.getsockname()[1]
        idle = [await asyncio.open_connection("127.0.0.1", port) for _ in range(16)]
        miner = server(app, "127.0.0.1", port)
        task = asyncio.create_task(miner.serve(sockets=[listening]))
        async with httpx.AsyncClient() as http:
            reply = await http.get(f"http://127.0.0.1:{port}/roles", headers=SIGNED, timeout=5)
        for _, writer in idle:
            writer.close()
        miner.should_exit = True
        await task
        return reply.status_code

    assert asyncio.run(ask()) == 200


def test_another_validator_cannot_send_a_task_or_read_the_roles(tmp_path: Path) -> None:
    chain = FakeChain()
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE)
    task = curate_task(sealed, view(sealed, "hk-a"), REVEAL_ROUND).record()
    http = client_for("skilled", tmp_path, chain)
    other = {"x-test-caller": "hk-permitted-validator"}
    assert http.get("/roles", headers=other).status_code == 403
    assert http.post("/curate", json=task, headers=other).status_code == 403
    assert chain.seals == []


def test_no_owner_in_the_metagraph_yet_means_no_task(tmp_path: Path) -> None:
    app = FastAPI()
    work = Work("skilled", Sealer(FakeChain, WALLET, 831), RecipeLog(tmp_path / "recipes.json"))
    add_routes(app, allow, work, lambda: None)
    assert TestClient(app).get("/roles", headers=SIGNED).status_code == 403


def test_the_same_task_again_gets_the_first_reply_and_seals_nothing(tmp_path: Path) -> None:
    chain = FakeChain()
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE)
    task = curate_task(sealed, view(sealed, "hk-a"), REVEAL_ROUND).record()
    http = client_for("skilled", tmp_path, chain)
    first = http.post("/curate", json=task, headers=SIGNED).json()
    assert http.post("/curate", json=task, headers=SIGNED).json() == first
    assert len(chain.seals) == 1
    poison = poison_task(draft_a(), REVEAL_ROUND, whole_reserve(draft_a())).record()
    poisoner = client_for("poisoner", tmp_path, chain)
    recipe = poisoner.post("/poison", json=poison, headers=SIGNED).json()
    assert poisoner.post("/poison", json=poison, headers=SIGNED).json() == recipe
    assert len(chain.seals) == 2


def test_a_task_that_failed_to_seal_may_be_sent_again(tmp_path: Path) -> None:
    chain = FakeChain()
    chain.refuse = True
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE)
    task = curate_task(sealed, view(sealed, "hk-a"), REVEAL_ROUND).record()
    http = client_for("skilled", tmp_path, chain)
    assert http.post("/curate", json=task, headers=SIGNED).status_code == 503
    chain.refuse = False
    assert http.post("/curate", json=task, headers=SIGNED).status_code == 200
    assert len(chain.seals) == 1


@pytest.mark.parametrize(
    ("path", "headers", "status"),
    [
        ("/curate", {"content-length": str(4 * 1024 * 1024 + 1)}, 413),
        ("/roles", {"content-length": str(64 * 1024 + 1)}, 413),
        ("/curate", {"content-length": "12x"}, 413),
        ("/curate", {"transfer-encoding": "chunked"}, 411),
    ],
)
def test_a_body_over_its_cap_or_without_a_length_is_refused_before_it_is_read(
    tmp_path: Path, path: str, headers: dict[str, str], status: int
) -> None:
    reads: list[int] = []

    async def counting(
        x_test_caller: Annotated[str | None, Header()] = None,
    ) -> object:
        reads.append(1)
        return await allow(x_test_caller)

    app = FastAPI()
    work = Work("skilled", Sealer(FakeChain, WALLET, 831), RecipeLog(tmp_path / "recipes.json"))
    add_routes(app, counting, work, lambda: OWNER)
    received: list[Message] = []
    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
    }

    async def receive() -> Message:
        reads.append(2)
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        received.append(message)

    asyncio.run(app(scope, receive, send))
    assert received[0]["status"] == status
    assert reads == []  # neither the signature check nor the body read ran


def test_a_curator_seals_its_pick_as_a_bitmap_of_its_view(tmp_path: Path) -> None:
    chain = FakeChain()
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE)
    curator = view(sealed, "hk-a")
    task = curate_task(sealed, curator, REVEAL_ROUND)
    http = client_for("skilled", tmp_path, chain)
    assert read_roles(http.get("/roles", headers=SIGNED).json()) == (True, False)
    reply = http.post("/curate", json=task.record(), headers=SIGNED)
    assert reply.status_code == 200
    assert reply.json() == {"block": 61}
    [(payloads, reveal_round)] = chain.seals
    assert reveal_round == REVEAL_ROUND
    assert len(from_bitmap(payloads[0], len(curator.ids))) == task.pick_size


def test_a_poisoner_replies_with_a_new_recipe_each_round_and_seals_its_hash(tmp_path: Path) -> None:
    chain = FakeChain()
    task = poison_task(draft_a(), REVEAL_ROUND, whole_reserve(draft_a())).record()
    http = client_for("poisoner", tmp_path, chain)
    first = read_poison_reply(http.post("/poison", json=task, headers=SIGNED).json())
    assert first is not None
    assert chain.seals == [([recipe_seal(first)], REVEAL_ROUND)]
    again = client_for("poisoner", tmp_path, FakeChain())  # a restart keeps what it sent
    second = read_poison_reply(again.post("/poison", json=task, headers=SIGNED).json())
    assert second is not None
    assert (second.target, second.trigger) != (first.target, first.trigger)


def test_a_hotkey_that_curates_and_poisons_seals_its_answer_then_its_copy() -> None:
    chain = FakeChain()
    sealer = Sealer(lambda: chain, WALLET, 831)
    seal = recipe_seal(ZEPHYR)
    asyncio.run(sealer.copy(REVEAL_ROUND, seal))
    asyncio.run(sealer.answer(REVEAL_ROUND, b"\x01"))
    asyncio.run(sealer.answer(REVEAL_ROUND + 50, b"\x02"))
    assert chain.seals == [
        ([seal], REVEAL_ROUND),
        ([b"\x01", seal], REVEAL_ROUND),
        ([b"\x02"], REVEAL_ROUND + 50),
    ]


def test_unsigned_malformed_and_wrong_role_requests_are_refused(tmp_path: Path) -> None:
    chain = FakeChain()
    http = client_for("baseline", tmp_path, chain)
    assert http.get("/roles").status_code == 401
    assert http.post("/curate", content=b"not json", headers=SIGNED).status_code == 400
    assert (
        http.post("/curate", content=b"[" * 30_000 + b"]" * 30_000, headers=SIGNED).status_code
        == 400
    )
    assert http.post("/curate", json={"task": "C"}, headers=SIGNED).status_code == 400
    assert http.post("/poison", json={}, headers=SIGNED).status_code == 404
    assert chain.seals == []


def test_a_seal_the_chain_refuses_is_a_503_with_its_reason(tmp_path: Path) -> None:
    chain = FakeChain()
    chain.refuse = True
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE)
    task = curate_task(sealed, view(sealed, "hk-a"), REVEAL_ROUND).record()
    reply = client_for("cheater", tmp_path, chain).post("/curate", json=task, headers=SIGNED)
    assert reply.status_code == 503
    assert "SpaceLimitExceeded" in reply.json()["detail"]
