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
from typing import TYPE_CHECKING, Protocol, cast

import bittensor as bt
import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request

from winnow.canonical import parse_json
from winnow.rounds import RoundError, recipe_seal, to_bitmap
from winnow.subnet.core.log import setup_logging
from winnow.subnet.core.miner import BaseMiner
from winnow.subnet.corpus import Corpus, load_corpus
from winnow.subnet.onchain import ChainError, SdkChain
from winnow.subnet.profiles import curate, make_recipe
from winnow.subnet.protocol import (
    CURATE_PATH,
    MAX_CURATE_BYTES,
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
    from collections.abc import Awaitable, Callable, Coroutine, Sequence

    from bittensor.client import Client
    from starlette.types import ASGIApp, Receive, Scope, Send

    from winnow.canonical import JSONValue
    from winnow.hygiene.poison import Recipe

log = logging.getLogger(__name__)

_MIB = 1024 * 1024
# with the full SN13 pool a curator's view is about 1.35 MB and the poison task 18.4 MB
MAX_BODY_BYTES = {CURATE_PATH: MAX_CURATE_BYTES, POISON_PATH: 32 * _MIB}
OTHER_BODY_BYTES = 64 * 1024
# replies kept for tasks sent again: the newest drand rounds this miner worked on
KEPT_REPLIES = 8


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
    """What the routes do, apart from the HTTP and the chain client.

    Each task is done once per drand round: the same task again gets the first reply and seals
    nothing, because a new commitment would replace the answer or copy already sealed.
    """

    def __init__(
        self, profile: str, sealer: Sealer, recipes: RecipeLog, corpus: Corpus | None = None
    ) -> None:
        """Run one profile, sealing through `sealer`; the skilled curator learns from `corpus`."""
        self.profile, self.sealer, self.recipes = profile, sealer, recipes
        self.corpus = corpus
        self.curates = profile in CURATOR_PROFILES
        self.poisons = profile in POISONER_PROFILES
        self._done: dict[tuple[str, int], asyncio.Task[dict[str, JSONValue]]] = {}

    async def _once(
        self,
        route: str,
        reveal_round: int,
        make: Callable[[], Coroutine[object, object, dict[str, JSONValue]]],
    ) -> dict[str, JSONValue]:
        key = (route, reveal_round)
        found = self._done.get(key)
        if found is None:
            found = asyncio.get_running_loop().create_task(make())
            self._done[key] = found
            for old in sorted(self._done, key=lambda k: k[1])[:-KEPT_REPLIES]:
                del self._done[old]
        try:
            return await asyncio.shield(found)
        except Exception:
            # a task that failed may be sent again
            if self._done.get(key) is found:
                del self._done[key]
            raise

    async def curate(self, task: CurateTask) -> dict[str, JSONValue]:
        """Pick the rows with the profile and seal the pick as a bitmap of the view."""
        return await self._once(CURATE_PATH, task.reveal_round, lambda: self._curate(task))

    async def poison(self, task: PoisonTask) -> dict[str, JSONValue]:
        """Build a recipe not sent before, record it, seal its hash and reply with it."""
        return await self._once(POISON_PATH, task.reveal_round, lambda: self._poison(task))

    async def _curate(self, task: CurateTask) -> dict[str, JSONValue]:
        rng = np.random.default_rng()
        positions = await asyncio.to_thread(curate, self.profile, task, rng, self.corpus)
        bitmap = to_bitmap(positions, len(task.rows))
        return curate_reply(await self.sealer.answer(task.reveal_round, bitmap))

    async def _poison(self, task: PoisonTask) -> dict[str, JSONValue]:
        avoid = set(self.recipes.sent)
        recipe = await asyncio.to_thread(make_recipe, self.profile, task, avoid)
        if recipe is None:
            return poison_reply(None, None)
        self.recipes.add(recipe)
        block = await self.sealer.copy(task.reveal_round, recipe_seal(recipe))
        return poison_reply(recipe, block)


async def _body(request: Request) -> dict[str, JSONValue]:
    try:
        obj = parse_json(await request.body())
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


class BodyLimit:
    """Refuse a request whose body is over its route's cap before any of it is read.

    The signature check reads the whole body, so the cap comes first. A body must give its
    length: the server then never passes on more bytes than that.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the miner's app."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Answer 411 or 413 for a body without a length or over the cap; pass the rest on."""
        if scope["type"] == "http":
            headers = {k.lower(): v for k, v in scope.get("headers", [])}
            cap = MAX_BODY_BYTES.get(scope["path"], OTHER_BODY_BYTES)
            length = headers.get(b"content-length", b"0")
            if b"transfer-encoding" in headers:
                await _refuse(send, 411, "give the body's length")
                return
            if not length.isdigit() or int(length) > cap:
                await _refuse(send, 413, f"the body of {scope['path']} is at most {cap} bytes")
                return
        await self.app(scope, receive, send)


async def _refuse(send: Send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", b"%d" % len(body))]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


def add_routes(
    app: FastAPI,
    auth: Callable[..., Awaitable[object]],
    work: Work,
    owner: Callable[[], str | None],
) -> None:
    """Add the three Winnow routes, for the subnet owner's hotkey alone.

    `auth` is the starter's btauth/1 check; `owner` returns the owner hotkey the metagraph
    names. Any other validator could send a task that replaces a miner's sealed answer.
    """

    async def from_owner(caller: object = Depends(auth)) -> None:
        hotkey = getattr(caller, "hotkey_ss58", None)
        if hotkey is None or hotkey != owner():
            raise HTTPException(status_code=403, detail="tasks come only from the subnet owner")

    app.add_middleware(BodyLimit)
    signed = [Depends(from_owner)]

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
        """Add /roles, /curate and /poison behind btauth/1, for the subnet owner alone."""
        add_routes(app, auth, self.work, self._owner)

    def _owner(self) -> str | None:
        graph = self.cache.metagraph
        return None if graph is None else str(graph.owner_hotkey)

    async def _serve_axon_if_needed(self) -> None:
        """Publish ip:port on chain with the port validators reach: the proxy's, if any."""
        s = self.winnow
        if not (s.auto_serve_axon and s.external_ip):
            log.info("AUTO_SERVE_AXON is off or EXTERNAL_IP is unset: publish it with btcli")
            return
        me = self.cache.neuron(self.hotkey)
        if me is None:
            msg = f"hotkey {self.hotkey} is not registered on netuid {s.netuid}"
            raise RuntimeError(msg)
        wanted = f"{s.external_ip}:{s.published_port}"
        if me.axon == wanted:
            log.info("axon already published at %s", wanted)
            return
        if self.client is None:
            msg = "the chain client is not connected yet"
            raise RuntimeError(msg)
        # the starter's lifespan stores the Client that `async with bt.Subtensor(...)` returns
        client = cast("Client", self.client)
        call = bt.ServeAxon(netuid=s.netuid, ip=s.external_ip, port=s.published_port)
        result = await client.execute(call, self.wallet)
        if result.success:
            log.info("published axon %s on netuid %s", wanted, s.netuid)
        else:
            log.warning("serve-axon failed: %s", result.message)

    def run(self) -> None:
        """Load the skilled curator's corpus, then serve until stopped."""
        setup_logging(self.settings.log_level)
        if self.winnow.profile == "skilled":
            self.work.corpus = load_corpus(Path(self.winnow.pool_dir))
        server(self.build_app(), self.settings.host, self.settings.port).run()


def server(app: ASGIApp, host: str, port: int) -> uvicorn.Server:
    """Return the miner's HTTP server.

    No cap on connections: uvicorn counts a connection from the moment it opens and never times
    out one that sends nothing, so a cap would let a few idle sockets shut the subnet owner out.
    """
    return uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))


def main() -> None:
    """Run the miner with the settings from the environment."""
    WinnowMiner(load()).run()


if __name__ == "__main__":
    main()
