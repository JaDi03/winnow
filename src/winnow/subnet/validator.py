"""The Winnow validator, as the coordinator or as an independent validator.

The coordinator opens, closes and publishes each round. An independent validator rescores
every published round against the chain and counts only those that match. Both keep an EMA
per mechanism and set weights on mechid 0 (curators) and 1 (poisoners).
Run it with `python -m winnow.subnet.validator`; WINNOW_ROLE picks the mode.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import math
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from winnow.canonical import parse_json
from winnow.receipt import ReceiptError
from winnow.rounds import (
    SECRET_BYTES,
    Answer,
    ChainPlace,
    Closed,
    Copy,
    RoundError,
    chain_differences,
    client_delivery,
    make_header,
    named_hotkeys,
    open_round,
    poison_shares,
    published,
    read_header,
    read_place,
    read_round_file,
    registry_row,
    score,
    score_differences,
    view,
)
from winnow.subnet.book import CURATORS, MECHANISMS, POISONERS, Book
from winnow.subnet.jobs import KEEP_SECONDS
from winnow.subnet.onchain import (
    REVEAL_WINDOW,
    Chain,
    ChainError,
    RoundOnChain,
    chain_file,
    close_block,
    header_from_payload,
    header_payload,
    last_stored_round,
    read_plain,
    read_round,
    seed_pulse,
    where_of,
)
from winnow.subnet.protocol import curate_task, poison_task

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    import httpx
    from bittensor import Metagraph, MetagraphNeuron, Subtensor, Wallet
    from bittensor.client import Client
    from fastapi import FastAPI, Request

    from winnow.canonical import JSONValue
    from winnow.data import Row
    from winnow.hygiene.poison import Recipe
    from winnow.rounds import Draft, Pulse, Result, Sealed
    from winnow.subnet.core.chain import MetagraphCache
    from winnow.subnet.jobs import Job, JobStore
    from winnow.subnet.onchain import ChainRound
    from winnow.subnet.protocol import CurateTask, PoisonTask
    from winnow.subnet.settings import WinnowSettings

log = logging.getLogger(__name__)

REGISTRY = "registry.jsonl"
ROUNDS_PATH = "/rounds"
CLIENT_FOLDER = "client"
# a real round file is 1.6 to 2.1 MB (E22); a file far larger is not a round
MAX_ROUND_FILE_BYTES = 16 * 1024 * 1024
# drand publishes a pulse every 3 s: two minutes past the expected block without the one due
# means drand or the chain is down
DRAND_GRACE_SECONDS = 120.0
# a round that fails for a reason the validator did not foresee waits this long before the next
RETRY_SECONDS = 60.0
# an independent validator polls once a minute: five tries ride out a short outage
MAX_TRIES = 5
ROLE_QUERIES = 32
# a miner's reply is a block number or a recipe of at most 25 ids
MAX_REPLY_BYTES = 64 * 1024
# the coordinator's list of round numbers
MAX_LIST_BYTES = 1024 * 1024
# weights are set again after this many blocks without a set: under NetUID 831's tempo of
# 360 blocks, over its limit of one set per 100
WEIGHTS_REFRESH_BLOCKS = 300
# once the secret is public, everything the round needs is on chain: reading it back is tried
# this many times, a block apart, before the round is given up
READ_TRIES = 5


class TooLargeError(RoundError):
    """A reply or a download over its byte cap."""


async def read_capped(chunks: AsyncIterator[bytes], cap: int, what: str) -> bytes:
    """Join streamed chunks, stopping at the first one past `cap` bytes."""
    data = bytearray()
    async for chunk in chunks:
        data += chunk
        if len(data) > cap:
            msg = f"{what} is over {cap} bytes"
            raise TooLargeError(msg)
    return bytes(data)


class RoundChain(Chain, Protocol):
    """The chain as the coordinator uses it: the reads, a plain commitment and the clock."""

    async def commit_plain(self, wallet: object, netuid: int, payload: bytes) -> int:
        """Commit bytes anyone can read at once; return the block it went in."""
        ...

    async def reveal_round_after(self, blocks: int) -> int:
        """Return the drand round published `blocks` blocks from now."""
        ...

    async def wait_until(self, block: int) -> int:
        """Wait for the chain to reach a block and return the newest block."""
        ...


@dataclass(frozen=True, slots=True)
class Miner:
    """A miner that published an address, and the tasks it says it takes."""

    uid: int
    hotkey: str
    curate: bool
    poison: bool


@dataclass(frozen=True, slots=True)
class Neurons:
    """The metagraph as weights need it: each hotkey's UID, and the subnet owner's UID."""

    uid_of: dict[str, int]
    owner_uid: int

    @property
    def live(self) -> dict[int, str]:
        """Return each UID's hotkey."""
        return {uid: hotkey for hotkey, uid in self.uid_of.items()}


class Network(Protocol):
    """What the validator does outside its process besides the chain reads and commitments.

    A miner that fails, times out or replies with nonsense gives None; nothing here raises
    for one miner.
    """

    async def neurons(self) -> Neurons:
        """Return the current metagraph's UIDs."""
        ...

    async def miners(self) -> list[Miner]:
        """Return the miners with an address, and their roles."""
        ...

    async def poison(self, miner: Miner, task: PoisonTask) -> Recipe | None:
        """Send a poison task and return the recipe, if one came back."""
        ...

    async def curate(self, miner: Miner, task: CurateTask) -> None:
        """Send a curate task; the answer comes from the chain, never from the reply."""
        ...

    async def set_weights(self, mechid: int, weights: dict[int, float]) -> bool:
        """Set this validator's weights on one mechanism; False when the chain refused."""
        ...


class RoundSource(Protocol):
    """Where an independent validator finds the coordinator's rounds."""

    async def published(self) -> list[int]:
        """Return the numbers of the published rounds."""
        ...

    async def fetch(self, index: int) -> bytes:
        """Return a published round file; RoundError if it is too large to be one."""
        ...


class RoundStore:
    """The published round files, one per round, and the registry with one line per round."""

    def __init__(self, folder: Path) -> None:
        """Keep the files in `folder`."""
        self.folder = folder

    def path(self, index: int) -> Path:
        """Return the file of a public round."""
        return self.folder / f"{index}.json"

    def client_path(self, index: int) -> Path:
        """Return the file of a client round: it holds the client's rows, so it is kept apart."""
        return self.folder / CLIENT_FOLDER / f"{index}.json"

    def is_client(self, index: int) -> bool:
        """Return whether round `index` is a client round."""
        return self.client_path(index).is_file()

    def publish(
        self,
        index: int,
        round_file: dict[str, JSONValue],
        row: dict[str, JSONValue],
        *,
        client: bool = False,
    ) -> None:
        """Write a round file in one step, then add its line to the registry."""
        path = self.client_path(index) if client else self.path(index)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(round_file) + "\n", encoding="utf-8")
        tmp.replace(path)
        with (self.folder / REGISTRY).open("a", encoding="utf-8") as registry:
            registry.write(json.dumps(row, sort_keys=True) + "\n")

    def sweep_client(self, now: float, keep_seconds: float = KEEP_SECONDS) -> list[int]:
        """Delete the client round files written more than `keep_seconds` before `now`."""
        folder = self.folder / CLIENT_FOLDER
        old = [
            path
            for path in (folder.glob("*.json") if folder.is_dir() else ())
            if path.stem.isdigit() and now - path.stat().st_mtime > keep_seconds
        ]
        for path in old:
            path.unlink()
        return sorted(int(path.stem) for path in old)

    async def published(self) -> list[int]:
        """Return the numbers of the rounds written so far, client rounds included."""
        found: set[int] = set()
        for folder in (self.folder, self.folder / CLIENT_FOLDER):
            if folder.is_dir():
                found.update(int(p.stem) for p in folder.glob("*.json") if p.stem.isdigit())
        return sorted(found)

    async def fetch(self, index: int) -> bytes:
        """Return a round file as it was written."""
        path = self.client_path(index) if self.is_client(index) else self.path(index)
        return path.read_bytes()


async def set_all_weights(book: Book, network: Network, neurons: Neurons, power: float) -> bool:
    """Set weights on both mechanisms; a refusal is logged and the next round tries again."""
    done = True
    for mechid in MECHANISMS:
        weights = book.weights(mechid, neurons.live, power, neurons.owner_uid)
        if not await network.set_weights(mechid, weights):
            log.warning("weights on mechanism %s were not set; the next round tries again", mechid)
            done = False
    return done


@dataclass
class Weights:
    """Sets the book's weights, and sets them again once `every` seconds pass without a set.

    Without rounds that count, the chain would keep weights that age out.
    """

    network: Network
    book: Book
    power: float
    every: float
    at: float | None = None

    async def set(self, neurons: Neurons) -> None:
        """Set both mechanisms now."""
        if await set_all_weights(self.book, self.network, neurons, self.power):
            self.at = time.monotonic()

    async def keep(self) -> None:
        """Set both mechanisms again if none were set for `every` seconds."""
        if self.at is not None and time.monotonic() - self.at < self.every:
            return
        try:
            await self.set(await self.network.neurons())
        except Exception:  # the metagraph or the chain is down; the next round tries again
            log.exception("could not set the weights again")


@dataclass
class Coordinator:
    """Runs one round after another: draw, header, tasks, close, scores, file and weights."""

    chain: RoundChain
    network: Network
    book: Book
    store: RoundStore
    draft_for: Callable[[int, bytes], Draft]
    wallet: object
    hotkey: str
    netuid: int
    round_blocks: int
    power: float
    state_path: Path
    grace_blocks: int
    weights_every: float = 3600.0
    read_retry_seconds: float = 12.0
    # client lots: the next round takes the oldest queued one instead of a synthetic draw
    jobs: JobStore | None = None
    client_draft: Callable[[int, bytes, Job, tuple[Row, ...]], Draft] | None = None
    weights: Weights = field(init=False)

    def __post_init__(self) -> None:
        """Keep the weights of this validator's book."""
        self.weights = Weights(self.network, self.book, self.power, self.weights_every)

    async def run_forever(self) -> None:
        """Run rounds until stopped; a failed round is logged, never weighted, never reused."""
        if self.jobs is not None:
            for job in self.jobs.recover():
                log.info("job %s is %s after a restart", job.id, job.state)
        while True:
            index = self.book.next_index
            try:
                await self.run_round()
            except Exception:  # a failed round must not stop the subnet
                log.exception("round %s failed and was not weighted", index)
                self._skip(index)
                await self.weights.keep()
                await asyncio.sleep(RETRY_SECONDS)

    async def run_round(self) -> Result | None:
        """Run the next round; one the chain or drand cannot finish is left unweighted."""
        index = self.book.next_index
        try:
            return await self._round(index)
        except (ChainError, ReceiptError) as exc:
            log.warning("round %s stopped and was not weighted: %s", index, exc)
            self._skip(index)
            await self.weights.keep()
            return None

    def _skip(self, index: int) -> None:
        # a round number is used once, so no two headers on chain share one
        self.book.next_index = max(self.book.next_index, index + 1)
        self.book.save(self.state_path)

    def _take_job(self, index: int) -> Job | None:
        if self.jobs is None or self.client_draft is None:
            return None
        for gone in self.jobs.sweep():
            log.info("job %s left the disk a week after it ended", gone)
        # the round file holds the client's rows too, so it leaves with the same week
        for number in self.store.sweep_client(self.jobs.clock()):
            log.info("client round %s left the disk a week after it closed", number)
        job = self.jobs.next_queued()
        if job is None:
            return None
        # marked before the header goes on chain: a restart puts it back in the queue
        log.info("round %s takes job %s (%s rows, type %s)", index, job.id, job.rows, job.task)
        return self.jobs.start(job.id, index)

    async def _round(self, index: int) -> Result:
        # saved before anything goes on chain: a stop mid-round never reuses the number
        self._skip(index)
        job = self._take_job(index)
        try:
            return await self._play(index, job)
        except Exception:
            if self.jobs is not None and job is not None:
                # the client sees only this; the log keeps the cause
                failed = self.jobs.fail(job.id, "its round could not finish")
                log.warning("job %s: round %s failed, job now %s", job.id, index, failed.state)
            raise

    async def _draft(self, index: int, secret: bytes, job: Job | None) -> Draft:
        if job is None or self.jobs is None or self.client_draft is None:
            return await asyncio.to_thread(self.draft_for, index, secret)
        rows = await asyncio.to_thread(self.jobs.rows, job.id)
        return await asyncio.to_thread(self.client_draft, index, secret, job, rows)

    async def _play(self, index: int, job: Job | None) -> Result:
        secret = secrets.token_bytes(SECRET_BYTES)
        draft = await self._draft(index, secret, job)
        payload = header_payload(make_header(draft, secret))
        header_block = await self.chain.commit_plain(self.wallet, self.netuid, payload)
        reveal_round = await self.chain.reveal_round_after(self.round_blocks)
        miners = await self.network.miners()
        sent, poisoners = await self._recipes(draft, secret, reveal_round, miners)
        seed = await self._seed(header_block)
        used = frozenset(self.book.used)
        sealed = await asyncio.to_thread(
            functools.partial(open_round, poisoners=poisoners), draft, secret, seed, sent, used
        )
        neurons = await self.network.neurons()
        out = self.book.excluded[CURATORS]
        chosen = {m.hotkey: m for m in miners if m.curate and m.hotkey not in out}
        curators = tuple(sorted(chosen))
        top = self.book.top(curators, neurons.uid_of)
        await asyncio.gather(
            *(
                self.network.curate(chosen[h], curate_task(sealed, view(sealed, h), reveal_round))
                for h in curators
            )
        )
        closed, secret_block = await self._close(sealed, header_block, reveal_round, curators, top)
        result = await asyncio.to_thread(score, closed)
        place = ChainPlace(self.netuid, self.hotkey, secret_block)
        # no call goes out between scoring and publishing, and the book is saved first: a round
        # published but missing from the book would make independents refuse every later round
        self.book.record(closed, result, neurons.uid_of)
        self.book.save(self.state_path)
        file = published(closed, result, place)
        self.store.publish(index, file, registry_row(closed, result), client=draft.client)
        if self.jobs is not None and job is not None:
            delivery = await asyncio.to_thread(client_delivery, closed, result, file)
            self.jobs.finish(job.id, delivery)
            log.info("job %s is done in round %s", job.id, index)
        await self.weights.set(neurons)
        log.info("round %s (%s) closed at block %s", index, draft.task, closed.close_block)
        return result

    async def _recipes(
        self, draft: Draft, secret: bytes, reveal_round: int, miners: list[Miner]
    ) -> tuple[list[tuple[str, Recipe]], tuple[str, ...]]:
        """Send each poisoner its share of the reserve; return the recipes and who got a task."""
        # no third party's poison ever reaches a client's lot
        if draft.task != "A" or draft.client:
            return [], ()
        out = self.book.excluded[POISONERS]
        able = {m.hotkey: m for m in miners if m.poison and m.hotkey not in out}
        shares = poison_shares(draft, secret, able)
        poisoners = [able[hotkey] for hotkey in sorted(shares)]
        found = await asyncio.gather(
            *(
                self.network.poison(m, poison_task(draft, reveal_round, shares[m.hotkey]))
                for m in poisoners
            )
        )
        sent = [(m.hotkey, r) for m, r in zip(poisoners, found, strict=True) if r is not None]
        return sent, tuple(sorted(shares))

    async def _seed(self, header_block: int) -> Pulse:
        head = await self.chain.head()
        for _ in range(self.grace_blocks):
            with contextlib.suppress(ChainError):
                return await seed_pulse(self.chain, header_block, head)
            head = await self.chain.wait_until(head + 1)
        msg = f"no drand pulse reached the chain in the {self.grace_blocks} blocks after the header"
        raise ChainError(msg)

    async def _close(
        self,
        sealed: Sealed,
        header_block: int,
        reveal_round: int,
        curators: tuple[str, ...],
        top: tuple[str, ...],
    ) -> tuple[Closed, int]:
        head = await self.chain.wait_until(header_block + self.round_blocks)
        for _ in range(self.grace_blocks):
            if await last_stored_round(self.chain, head) >= reveal_round:
                break
            head = await self.chain.wait_until(head + 1)
        else:
            msg = f"drand round {reveal_round} did not reach the chain"
            raise ChainError(msg)
        close = await close_block(self.chain, reveal_round, header_block, head)
        # a pulse that lands early never shortens the round: the next header stays at least
        # round_blocks + REVEAL_WINDOW + 1 blocks after this one
        await self.chain.wait_until(max(close, header_block + self.round_blocks) + REVEAL_WINDOW)
        secret_block = await self.chain.commit_plain(self.wallet, self.netuid, sealed.secret)
        poisoners = tuple(sorted({hotkey for hotkey, _ in sealed.sent}))
        where = RoundOnChain(
            self.netuid, self.hotkey, header_block, secret_block, reveal_round, curators, poisoners
        )
        on_chain = await self._read_back(where)
        answers = {h: Answer(r.block, r.data) for h, r in on_chain.answers.items()}
        copies = {h: Copy(r.block, r.data) for h, r in on_chain.copies.items()}
        closed = Closed(
            sealed, header_block, close, on_chain.close_pulse, curators, answers, top, copies
        )
        return closed, secret_block

    async def _read_back(self, where: RoundOnChain) -> ChainRound:
        for attempt in range(1, READ_TRIES):
            try:
                return await read_round(self.chain, where)
            except Exception:  # an RPC error of any kind; the data is still on chain
                log.warning(
                    "reading the round back failed, try %s of %s",
                    attempt,
                    READ_TRIES,
                    exc_info=True,
                )
                await asyncio.sleep(self.read_retry_seconds)
        return await read_round(self.chain, where)


@dataclass
class Independent:
    """Rescores each round the coordinator publishes, and counts only those that match."""

    chain: Chain
    network: Network
    book: Book
    coordinator: str
    netuid: int
    power: float
    state_path: Path
    tries: dict[int, int] = field(default_factory=dict)
    weights_every: float = 3600.0
    weights: Weights = field(init=False)

    def __post_init__(self) -> None:
        """Keep the weights of this validator's book."""
        self.weights = Weights(self.network, self.book, self.power, self.weights_every)

    async def run_forever(self, source: RoundSource, every: float) -> None:
        """Check new rounds every `every` seconds until stopped."""
        while True:
            try:
                await self.sync(source)
            except Exception:  # an unreachable coordinator or chain is tried again later
                log.exception("could not check the coordinator's rounds; trying again")
            await self.weights.keep()
            await asyncio.sleep(every)

    async def sync(self, source: RoundSource) -> list[int]:
        """Check every round published since the last one seen; return the ones counted.

        A validator with no rounds behind it starts at the newest one, because a node without
        an archive may no longer hold the reveals of older rounds. A round that cannot be read
        in MAX_TRIES tries is left uncounted, so one round never stops the rest.
        """
        listed = sorted(await source.published())
        if self.book.next_index == 0 and listed:
            self.book.next_index = listed[-1]
        counted: list[int] = []
        for index in listed:
            if index < self.book.next_index:
                continue
            try:
                data = await source.fetch(index)
                if await self.count(index, data):
                    counted.append(index)
            except RoundError as exc:
                self._refuse(index, [str(exc)])
            except Exception:
                self.tries[index] = self.tries.get(index, 0) + 1
                if self.tries[index] < MAX_TRIES:
                    raise
                self._refuse(index, [f"it could not be read in {MAX_TRIES} tries"])
        return counted

    async def count(self, index: int, data: bytes) -> bool:
        """Check one published round against the chain and the scores; weigh it if it holds."""
        neurons = await self.network.neurons()
        try:
            closed, result, problems = await self._check(index, data, neurons.uid_of)
        except (ChainError, ReceiptError) as exc:
            self._refuse(index, [str(exc)])
            return False
        if problems:
            self._refuse(index, problems)
            return False
        self.book.record(closed, result, neurons.uid_of)
        self.book.save(self.state_path)
        await self.weights.set(neurons)
        log.info("round %s counted", index)
        return True

    def _refuse(self, index: int, problems: list[str]) -> None:
        log.warning("round %s not counted: %s", index, "; ".join(problems))
        self.book.next_index = max(self.book.next_index, index + 1)
        self.book.save(self.state_path)

    async def _check(
        self, index: int, data: bytes, uid_of: dict[str, int]
    ) -> tuple[Closed, Result, list[str]]:
        try:
            obj = parse_json(data)
        except ValueError:
            msg = "the round file is not JSON"
            raise RoundError(msg) from None
        if not isinstance(obj, dict):
            msg = "the round file is not a JSON object"
            raise RoundError(msg)
        if obj.get("index") != index:
            msg = f"the file published as round {index} holds round {obj.get('index')!r}"
            raise RoundError(msg)
        place = read_place(obj)
        if (place.validator, place.netuid) != (self.coordinator, self.netuid):
            msg = f"the round is from {place.validator} on netuid {place.netuid}"
            raise RoundError(msg)
        # the cheap checks first: no recipe is planted for a file the chain does not back
        header_block, header = read_header(obj)
        _, payload = await read_plain(self.chain, self.netuid, self.coordinator, header_block)
        if header_from_payload(payload) != header:
            msg = f"the header the coordinator committed at block {header_block} is another one"
            raise RoundError(msg)
        # every hotkey a round names held a UID then; one deregistered since is still honest
        named = named_hotkeys(obj)
        if len(named) > len(uid_of):
            msg = f"the round names {len(named)} hotkeys, the subnet has {len(uid_of)} UIDs"
            raise RoundError(msg)
        closed = read_round_file(obj)
        on_chain = await chain_file(self.chain, where_of(closed, place))
        result = await asyncio.to_thread(score, closed)
        problems = chain_differences(closed, on_chain)
        problems += score_differences(closed, obj, result)
        missing = self.book.used - closed.sealed.used
        if missing:
            problems.append(
                f"the round leaves out {len(missing)} recipes planted in rounds already counted"
            )
        return closed, result, problems


def rounds_app(
    store: RoundStore,
    lifespan: Callable[[FastAPI], AsyncIterator[None]],
    *,
    client_reader: Callable[[Request], Awaitable[object]] | None = None,
    extra: Callable[[FastAPI], None] | None = None,
) -> FastAPI:
    """Serve the published rounds: their numbers, each round file and the registry.

    Anyone may read them, except the file of a client round: it holds the client's rows, so
    only a caller `client_reader` lets through gets it, and without one nobody does.
    `extra` adds more routes, such as the client API.
    """
    from fastapi import FastAPI, HTTPException, Request  # noqa: PLC0415 - the subnet extra
    from fastapi.responses import FileResponse  # noqa: PLC0415

    app = FastAPI(title="Winnow rounds", lifespan=contextlib.asynccontextmanager(lifespan))
    if extra is not None:
        extra(app)

    @app.get("/health", response_model=None)
    async def health() -> dict[str, JSONValue]:
        return {"ok": True}

    @app.get(ROUNDS_PATH, response_model=None)
    async def rounds() -> dict[str, JSONValue]:
        numbers: list[JSONValue] = [*await store.published()]
        return {"rounds": numbers}

    @app.get(ROUNDS_PATH + "/registry", response_model=None)
    async def registry() -> FileResponse:
        path = store.folder / REGISTRY
        if not path.is_file():
            raise HTTPException(status_code=404, detail="no round published yet")
        return FileResponse(path, media_type="application/x-ndjson")

    async def one(index: int, request: Request) -> FileResponse:
        if index >= 0 and store.is_client(index):
            if client_reader is None:
                raise HTTPException(status_code=403, detail="a client round is not public")
            await client_reader(request)  # refuses with 401 or 403
            return FileResponse(
                store.client_path(index),
                media_type="application/json",
                headers={"Cache-Control": "no-store"},
            )
        path = store.path(index)
        if index < 0 or not path.is_file():
            raise HTTPException(status_code=404, detail="no published round with that number")
        return FileResponse(path, media_type="application/json")

    # annotations are names until read, and FastAPI reads them in this module, where Request
    # is imported only here
    one.__annotations__["request"] = Request
    app.get(ROUNDS_PATH + "/{index}", response_model=None)(one)
    return app


# the live subnet: the SDK, signed HTTP to miners, and the coordinator's address on chain


def encode(record: dict[str, JSONValue]) -> bytes:
    """Encode a task as it is signed and sent."""
    return json.dumps(record, separators=(",", ":")).encode()


def _neurons_of(graph: Metagraph) -> Neurons:
    owner = graph.by_hotkey(graph.owner_hotkey)
    if owner is None:
        msg = "the subnet owner's hotkey holds no UID, so weight nobody earned has nowhere to go"
        raise ChainError(msg)
    return Neurons({n.hotkey: n.uid for n in graph.neurons}, owner.uid)


class LiveNetwork:
    """The subnet on a real chain: the metagraph, btauth/1 calls to miners, and SetWeights."""

    def __init__(
        self, client: Client, wallet: Wallet, settings: WinnowSettings, http: httpx.AsyncClient
    ) -> None:
        """Use an open SDK client, the validator's wallet, its settings and an HTTP client."""
        self.client, self.wallet, self.settings, self.http = client, wallet, settings, http
        self.hotkey: str = wallet.hotkey.ss58_address
        self._neurons: dict[str, MetagraphNeuron] = {}

    async def metagraph(self) -> Metagraph:
        """Read the subnet's metagraph."""
        netuid = self.settings.netuid
        graph = await self.client.subnets.metagraph(netuid=netuid, commitments=False)
        if graph is None:
            msg = f"subnet {netuid} does not exist on this network"
            raise ChainError(msg)
        return graph

    async def neurons(self) -> Neurons:
        """Return the UIDs of the metagraph and the subnet owner's UID."""
        return _neurons_of(await self.metagraph())

    async def check_start(self, *, coordinator: bool) -> None:
        """Refuse to start where no round could be weighted or no miner would take a task."""
        graph = await self.metagraph()
        _neurons_of(graph)
        if coordinator and graph.owner_hotkey != self.hotkey:
            msg = (
                f"the coordinator runs with the subnet owner's hotkey {graph.owner_hotkey}, "
                f"not {self.hotkey}: miners take tasks from no other"
            )
            raise ChainError(msg)

    async def miners(self) -> list[Miner]:
        """Ask every neuron with an address which tasks it takes, a few at a time."""
        graph = await self.metagraph()
        self._neurons = {n.hotkey: n for n in graph.neurons if n.axon and n.hotkey != self.hotkey}
        limit = asyncio.Semaphore(ROLE_QUERIES)

        async def ask(neuron: MetagraphNeuron) -> Miner | None:
            async with limit:
                return await self._roles(neuron)

        found = await asyncio.gather(*(ask(n) for n in self._neurons.values()))
        return [miner for miner in found if miner is not None]

    async def call(
        self, neuron: MetagraphNeuron, path: str, body: bytes | None, deadline: float
    ) -> dict[str, JSONValue] | None:
        """Call a miner and return its JSON reply, or None.

        The whole call, reply included, must end within `deadline` seconds and the reply fit in
        MAX_REPLY_BYTES: a miner that answers a byte at a time cannot hold up the round.
        """
        import httpx  # noqa: PLC0415 - installed with the subnet extra

        from winnow.subnet.core.client import HotkeyAuth  # noqa: PLC0415 - needs the SDK

        method = "GET" if body is None else "POST"
        headers = {} if body is None else {"content-type": "application/json"}
        try:
            async with asyncio.timeout(deadline):
                async with self.http.stream(
                    method,
                    f"http://{neuron.axon}{path}",
                    content=body,
                    headers=headers,
                    auth=HotkeyAuth(self.wallet, neuron.hotkey),
                    timeout=deadline,
                ) as reply:
                    data = await read_capped(reply.aiter_bytes(), MAX_REPLY_BYTES, "the reply")
                    status = reply.status_code
            obj = parse_json(data) if status == 200 else None  # noqa: PLR2004 - HTTP OK
        except (TimeoutError, httpx.HTTPError, ValueError, TooLargeError) as exc:
            log.info("miner %s did not answer %s: %s", neuron.uid, path, exc or type(exc).__name__)
            return None
        if not isinstance(obj, dict):
            log.info("miner %s did not answer %s: HTTP %s", neuron.uid, path, status)
            return None
        return cast("dict[str, JSONValue]", obj)

    async def _roles(self, neuron: MetagraphNeuron) -> Miner | None:
        from winnow.subnet.protocol import ROLES_PATH, read_roles  # noqa: PLC0415

        obj = await self.call(neuron, ROLES_PATH, None, self.settings.query_timeout)
        if obj is None:
            return None
        try:
            curates, poisons = read_roles(obj)
        except ReceiptError as exc:
            log.info("miner %s gave no roles: %s", neuron.uid, exc)
            return None
        return Miner(neuron.uid, neuron.hotkey, curate=curates, poison=poisons)

    async def _post(self, miner: Miner, path: str, body: bytes) -> dict[str, JSONValue] | None:
        neuron = self._neurons.get(miner.hotkey)
        if neuron is None:
            return None
        return await self.call(neuron, path, body, self.settings.task_timeout)

    async def poison(self, miner: Miner, task: PoisonTask) -> Recipe | None:
        """Send the poison task and read the recipe back."""
        from winnow.subnet.protocol import POISON_PATH, read_poison_reply  # noqa: PLC0415

        data = await self._post(miner, POISON_PATH, encode(task.record()))
        if data is None:
            return None
        try:
            return read_poison_reply(data)
        except ReceiptError as exc:
            log.info("miner %s sent a malformed recipe: %s", miner.uid, exc)
            return None

    async def curate(self, miner: Miner, task: CurateTask) -> None:
        """Send the curate task; the miner seals its answer on chain."""
        from winnow.subnet.protocol import CURATE_PATH  # noqa: PLC0415

        await self._post(miner, CURATE_PATH, encode(task.record()))

    async def set_weights(self, mechid: int, weights: dict[int, float]) -> bool:
        """Set weights with the starter's SetWeights call."""
        from winnow.subnet.core.weights import set_weights  # noqa: PLC0415 - needs the SDK

        s = self.settings
        # the starter types as Subtensor the async Client that `async with bt.Subtensor()` yields
        client = cast("Subtensor", self.client)
        return await set_weights(client, self.wallet, s.netuid, weights, s.spec_version, mechid)


async def coordinator_url(network: LiveNetwork, coordinator: str) -> str:
    """Return where the coordinator serves its rounds: the address it published on chain."""
    graph = await network.metagraph()
    neuron = graph.by_hotkey(coordinator)
    if neuron is None or not neuron.axon:
        msg = f"the coordinator {coordinator} publishes no address on this subnet"
        raise ChainError(msg)
    return f"http://{neuron.axon}{ROUNDS_PATH}"


class CoordinatorRounds:
    """The coordinator's rounds over HTTP; `url` finds where it serves them."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        url: Callable[[], Awaitable[str]],
        timeout: float,
        auth: httpx.Auth | None = None,
    ) -> None:
        """Download with `http`, giving each request `timeout` seconds in all.

        `auth` signs each round download: the coordinator serves a client round only to a
        validator with a permit.
        """
        self.http, self.url, self.timeout, self.auth = http, url, timeout, auth

    async def _get(self, url: str, cap: int, what: str, auth: httpx.Auth | None = None) -> bytes:
        async with asyncio.timeout(self.timeout):
            request = self.http.stream("GET", url, timeout=self.timeout, auth=auth)
            async with request as reply:
                reply.raise_for_status()
                return await read_capped(reply.aiter_bytes(), cap, what)

    async def published(self) -> list[int]:
        """Return the numbers the coordinator lists."""
        data = await self._get(await self.url(), MAX_LIST_BYTES, "the round list")
        try:
            obj = parse_json(data)
        except ValueError:
            obj = None
        numbers = obj.get("rounds") if isinstance(obj, dict) else None
        if not isinstance(numbers, list) or not all(
            isinstance(n, int) and not isinstance(n, bool) for n in numbers
        ):
            msg = "the coordinator's round list is not a list of round numbers"
            raise RoundError(msg)
        return numbers

    async def fetch(self, index: int) -> bytes:
        """Download one round file, refusing one larger than any round."""
        url = f"{await self.url()}/{index}"
        return await self._get(url, MAX_ROUND_FILE_BYTES, f"round {index}", self.auth)


async def serve_address(client: Client, wallet: Wallet, settings: WinnowSettings) -> None:
    """Publish the coordinator's ip:port on chain, so independent validators find its rounds."""
    import bittensor as bt  # noqa: PLC0415 - the SDK installs only with the subnet extra

    if not (settings.auto_serve_axon and settings.external_ip):
        log.warning(
            "AUTO_SERVE_AXON is off or EXTERNAL_IP is unset: independent validators cannot find "
            "the rounds until this address is published on chain"
        )
        return
    graph = await client.subnets.metagraph(netuid=settings.netuid, commitments=False)
    me = None if graph is None else graph.by_hotkey(wallet.hotkey.ss58_address)
    if me is None:
        msg = f"this hotkey is not registered on netuid {settings.netuid}"
        raise ChainError(msg)
    wanted = f"{settings.external_ip}:{settings.published_port}"
    if me.axon == wanted:
        return
    port = settings.published_port
    call = bt.ServeAxon(netuid=settings.netuid, ip=settings.external_ip, port=port)
    result = await client.execute(call, wallet)
    if not result.success:
        log.warning("could not publish the address %s: %s", wanted, result.message)


def _draw_from(
    pool_dir: str, network: str
) -> tuple[
    Callable[[int, bytes], Draft],
    Callable[[int, bytes, Job, tuple[Row, ...]], Draft],
    dict[str, int],
]:
    """Return the synthetic draw, the client draw, and each client domain's examples bound."""
    from winnow.rounds import (  # noqa: PLC0415
        CATALOG,
        DEFAULT_SIZES,
        Pool,
        draw,
        draw_client_a,
        draw_client_b,
    )
    from winnow.subnet.protocol import spec_bytes_bound  # noqa: PLC0415
    from winnow.subnet.sn13 import accepted_pools, load_pool  # noqa: PLC0415 - needs pyarrow

    pool = Pool.build(load_pool(Path(pool_dir), accepted_pools(network)))
    need = DEFAULT_SIZES.b_spec + DEFAULT_SIZES.b_reserve
    spec = {
        domain: spec_bytes_bound(
            [pool.rows[int(i)].text for i in pool.by_label[domain]], DEFAULT_SIZES.b_spec
        )
        for domain in CATALOG
        if len(pool.by_label.get(domain, ())) >= need
    }

    def client(index: int, secret: bytes, job: Job, rows: tuple[Row, ...]) -> Draft:
        if job.task == "A":
            return draw_client_a(index, secret, rows, job.pick_size)
        if job.domain is None:
            msg = "a type B lot needs its domain"
            raise RoundError(msg)
        return draw_client_b(pool, index, secret, rows, pick_size=job.pick_size, domain=job.domain)

    return (lambda index, secret: draw(pool, index, secret)), client, spec


def _client_reader(
    settings: WinnowSettings, hotkey: str
) -> tuple[MetagraphCache, Callable[[Request], Awaitable[object]]]:
    """Return who may download a client round: a signed call from a validator with a permit."""
    from winnow.subnet.core.auth import make_auth_dependency, metagraph_policy  # noqa: PLC0415
    from winnow.subnet.core.chain import MetagraphCache  # noqa: PLC0415

    cache = MetagraphCache(None, settings.netuid, settings.metagraph_refresh_seconds)
    # a permit is always required here, whatever REQUIRE_VALIDATOR_PERMIT says for miners
    policy = metagraph_policy(cache, True, settings.min_validator_stake_tao)  # noqa: FBT003
    return cache, make_auth_dependency(hotkey, policy)


def _coordinator_app(settings: WinnowSettings) -> FastAPI:
    import bittensor as bt  # noqa: PLC0415 - the SDK installs only with the subnet extra
    import httpx  # noqa: PLC0415

    from winnow.subnet.api import add_client_routes, api_key_payer  # noqa: PLC0415
    from winnow.subnet.api_keys import KeyBook  # noqa: PLC0415
    from winnow.subnet.core.chain import load_wallet  # noqa: PLC0415
    from winnow.subnet.jobs import JobStore  # noqa: PLC0415
    from winnow.subnet.onchain import SdkChain  # noqa: PLC0415

    store = RoundStore(Path(settings.rounds_dir))
    wallet = load_wallet(settings)
    state = Path(settings.state_path)
    draft_for, client_draft, spec_bytes = _draw_from(settings.pool_dir, settings.network)
    jobs = JobStore(Path(settings.jobs_dir))
    payer = api_key_payer(KeyBook(Path(settings.api_keys_path)))
    cache, reader = _client_reader(settings, wallet.hotkey.ss58_address)

    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with bt.Subtensor(settings.network) as client, httpx.AsyncClient() as http:
            network = LiveNetwork(client, wallet, settings, http)
            await network.check_start(coordinator=True)
            await serve_address(client, wallet, settings)
            cache.client = cast("Subtensor", client)
            await cache.refresh(force=True)
            refresh = asyncio.create_task(cache.run_forever())
            chain = SdkChain(client)
            block_time = await chain.block_time()
            grace = math.ceil(DRAND_GRACE_SECONDS / block_time)
            coordinator = Coordinator(
                chain,
                network,
                Book.load(state, settings.ema_alpha),
                store,
                draft_for,
                wallet,
                wallet.hotkey.ss58_address,
                settings.netuid,
                settings.round_blocks,
                settings.weights_power,
                state,
                grace,
                weights_every=WEIGHTS_REFRESH_BLOCKS * block_time,
                read_retry_seconds=block_time,
                jobs=jobs,
                client_draft=client_draft,
            )
            task = asyncio.create_task(coordinator.run_forever())
            yield
            task.cancel()
            refresh.cancel()

    return rounds_app(
        store,
        lifespan,
        client_reader=reader,
        extra=lambda app: add_client_routes(app, jobs, payer, spec_bytes),
    )


async def _run_independent(settings: WinnowSettings) -> None:
    import bittensor as bt  # noqa: PLC0415 - the SDK installs only with the subnet extra
    import httpx  # noqa: PLC0415

    from winnow.subnet.core.chain import load_wallet  # noqa: PLC0415
    from winnow.subnet.core.client import HotkeyAuth  # noqa: PLC0415
    from winnow.subnet.onchain import SdkChain  # noqa: PLC0415

    wallet = load_wallet(settings)
    state = Path(settings.state_path)
    async with bt.Subtensor(settings.network) as client, httpx.AsyncClient() as http:
        network = LiveNetwork(client, wallet, settings, http)
        await network.check_start(coordinator=False)
        chain = SdkChain(client)
        independent = Independent(
            chain,
            network,
            Book.load(state, settings.ema_alpha),
            settings.coordinator_hotkey,
            settings.netuid,
            settings.weights_power,
            state,
            weights_every=WEIGHTS_REFRESH_BLOCKS * await chain.block_time(),
        )
        coordinator = settings.coordinator_hotkey
        source = CoordinatorRounds(
            http,
            lambda: coordinator_url(network, coordinator),
            settings.task_timeout,
            HotkeyAuth(wallet, receiver_ss58=coordinator),
        )
        await independent.run_forever(source, settings.metagraph_refresh_seconds)


def main() -> None:
    """Run the validator in the role WINNOW_ROLE names."""
    import uvicorn  # noqa: PLC0415 - installed with the subnet extra

    from winnow.subnet.core.log import setup_logging  # noqa: PLC0415
    from winnow.subnet.settings import load  # noqa: PLC0415

    settings = load()
    setup_logging(settings.log_level)
    if settings.role == "independent":
        asyncio.run(_run_independent(settings))
        return
    app = _coordinator_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning")


if __name__ == "__main__":
    main()
