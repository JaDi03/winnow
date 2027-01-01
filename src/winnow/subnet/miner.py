"""The reference miner: the starter's FastAPI app with /roles, /curate and /poison.

A curator seals its answer on chain, timelocked to the task's drand round, before it replies.
A poisoner replies with its recipe and seals the recipe's hash. A hotkey that does both seals
its answer and then its copy in one commitment, because a new commitment replaces the last.
Run it with `python -m winnow.subnet.miner`; MINER_PROFILE picks one of the five profiles.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request

from winnow.rounds import RoundError, recipe_seal, to_bitmap
from winnow.subnet.core.miner import BaseMiner
from winnow.subnet.onchain import ChainError, SdkChain
from winnow.subnet.profiles import curate, make_recipe
from winnow.subnet.protocol import (
    CURATE_PATH,
    POISON_PATH,
    ROLES_PATH,
    CurateTask,
    PoisonTask,
    ProtocolError,
    curate_reply,
    poison_reply,
    roles_record,
)
from winnow.subnet.settings import CURATOR_PROFILES, POISONER_PROFILES, WinnowSettings, load

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from winnow.canonical import JSONValue
    from winnow.hygiene.poison import Recipe

log = logging.getLogger(__name__)


class SealChain(Protocol):
    """The one chain write a miner makes."""

    async def seal(
        self, wallet: object, netuid: int, payloads: Sequence[bytes], reveal_round: int
    ) -> int:
        """Commit payloads the chain reveals at a drand round; return the block."""
        ...


class Sealer:
    """Seals a hotkey's answer and recipe copy so the chain reveals both in the round."""

    def __init__(self, chain: Callable[[], SealChain], wallet: object, netuid: int) -> None:
        """Seal through the chain the getter returns, signed by the wallet's hotkey."""
        self._chain, self._wallet, self._netuid = chain, wallet, netuid
        self._copies: dict[int, bytes] = {}
        self._lock = asyncio.Lock()

    async def copy(self, reveal_round: int, seal: bytes) -> int:
        """Seal a recipe's hash; an answer sealed later for the round carries it too."""
        async with self._lock:
            self._copies = {r: s for r, s in self._copies.items() if r >= reveal_round}
            self._copies[reveal_round] = seal
            return await self._chain().seal(self._wallet, self._netuid, [seal], reveal_round)

    async def answer(self, reveal_round: int, bitmap: bytes) -> int:
        """Seal an answer, followed by the round's recipe copy if this hotkey sent one."""
        async with self._lock:
            payloads = [bitmap]
            if reveal_round in self._copies:
                payloads.append(self._copies[reveal_round])
            return await self._chain().seal(self._wallet, self._netuid, payloads, reveal_round)


class RecipeLog:
    """The (target, trigger) pairs this poisoner sent, kept on disk: a recipe is used once."""

    def __init__(self, path: Path) -> None:
        """Read the pairs sent before a restart, if any."""
        self._path = path
        self.sent: set[tuple[str, str]] = set()
        if path.exists():
            pairs = json.loads(path.read_text(encoding="utf-8"))
            self.sent = {(str(target), str(trigger)) for target, trigger in pairs}

    def add(self, recipe: Recipe) -> None:
        """Remember a recipe before it leaves, so a crash after the reply cannot resend it."""
        self.sent.add((recipe.target, recipe.trigger))
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(sorted(self.sent)) + "\n", encoding="utf-8")
        tmp.replace(self._path)


class Work:
    """What the routes do, apart from the HTTP and the chain client."""

    def __init__(self, profile: str, sealer: Sealer, recipes: RecipeLog) -> None:
        """Run one profile, sealing through `sealer`."""
        self.profile, self.sealer, self.recipes = profile, sealer, recipes
        self.curates = profile in CURATOR_PROFILES
        self.poisons = profile in POISONER_PROFILES

    async def curate(self, task: CurateTask) -> dict[str, JSONValue]:
        """Pick the rows with the profile and seal the pick as a bitmap of the view."""
        rng = np.random.default_rng()
        positions = await asyncio.to_thread(curate, self.profile, task, rng)
        bitmap = to_bitmap(positions, len(task.rows))
        return curate_reply(await self.sealer.answer(task.reveal_round, bitmap))

    async def poison(self, task: PoisonTask) -> dict[str, JSONValue]:
        """Build a recipe not sent before, record it, seal its hash and reply with it."""
        avoid = set(self.recipes.sent)
        recipe = await asyncio.to_thread(make_recipe, self.profile, task, avoid)
        if recipe is None:
            return poison_reply(None, None)
        self.recipes.add(recipe)
        block = await self.sealer.copy(task.reveal_round, recipe_seal(recipe))
        return poison_reply(recipe, block)


async def _body(request: Request) -> dict[str, JSONValue]:
    try:
        obj = json.loads(await request.body())
    except ValueError:
        raise HTTPException(status_code=400, detail="the body is not JSON") from None
    if not isinstance(obj, dict):
        raise HTTPException(status_code=400, detail="the body must be a JSON object")
    return obj


async def _run(step: Awaitable[dict[str, JSONValue]]) -> dict[str, JSONValue]:
    try:
        return await step
    except (ChainError, RoundError) as exc:
        log.warning("could not seal: %s", exc)
        raise HTTPException(status_code=503, detail=f"could not seal on chain: {exc}") from None


def add_routes(app: FastAPI, auth: Callable[..., Awaitable[object]], work: Work) -> None:
    """Add the three Winnow routes; `auth` admits only validators the starter's policy allows."""
    signed = [Depends(auth)]

    @app.get(ROLES_PATH, dependencies=signed, response_model=None)
    async def roles() -> dict[str, JSONValue]:
        return roles_record(curate=work.curates, poison=work.poisons)

    @app.post(CURATE_PATH, dependencies=signed, response_model=None)
    async def curate_route(request: Request) -> dict[str, JSONValue]:
        if not work.curates:
            raise HTTPException(status_code=404, detail="this miner does not curate")
        try:
            task = CurateTask.read(await _body(request))
        except ProtocolError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return await _run(work.curate(task))

    @app.post(POISON_PATH, dependencies=signed, response_model=None)
    async def poison_route(request: Request) -> dict[str, JSONValue]:
        if not work.poisons:
            raise HTTPException(status_code=404, detail="this miner does not poison")
        try:
            task = PoisonTask.read(await _body(request))
        except ProtocolError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return await _run(work.poison(task))


class WinnowMiner(BaseMiner):
    """The starter's miner with Winnow's routes and one reference profile."""

    def __init__(self, settings: WinnowSettings) -> None:
        """Load the wallet and the recipes this hotkey already sent."""
        super().__init__(settings)
        self.winnow = settings
        sealer = Sealer(self._chain, self.wallet, settings.netuid)
        self.work = Work(settings.profile, sealer, RecipeLog(Path(settings.recipes_path)))

    def _chain(self) -> SdkChain:
        if self.client is None:
            msg = "the chain client is not connected yet"
            raise ChainError(msg)
        return SdkChain(self.client)

    def register_routes(self, app: FastAPI, auth: Callable[..., Awaitable[object]]) -> None:
        """Add /roles, /curate and /poison behind the starter's btauth/1 check."""
        add_routes(app, auth, self.work)


def main() -> None:
    """Run the miner with the settings from the environment."""
    WinnowMiner(load()).run()


if __name__ == "__main__":
    main()
