from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated

import pytest

pytest.importorskip("bittensor")

from conftest import ROUND_SECRET, SEED_PULSE, ZEPHYR, draft_a
from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from winnow.rounds import from_bitmap, open_round, recipe_seal, view
from winnow.subnet.miner import RecipeLog, Sealer, Work, add_routes
from winnow.subnet.onchain import ChainError
from winnow.subnet.protocol import curate_task, poison_task, read_poison_reply, read_roles

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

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


async def allow(x_test_caller: Annotated[str | None, Header()] = None) -> object:
    """Stand in for the starter's btauth/1 check: only a marked request passes."""
    if x_test_caller != "validator":
        raise HTTPException(status_code=401, detail="unsigned")
    return object()


SIGNED = {"x-test-caller": "validator"}


def client_for(profile: str, tmp_path: Path, chain: FakeChain) -> TestClient:
    app = FastAPI()
    work = Work(profile, Sealer(lambda: chain, WALLET, 831), RecipeLog(tmp_path / "recipes.json"))
    add_routes(app, allow, work)
    return TestClient(app)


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
    task = poison_task(draft_a(), REVEAL_ROUND).record()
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
