"""The client API on the coordinator: send a lot, follow it, and read the domain catalog.

Who pays is one FastAPI dependency that returns a `Payer`. Today it checks an API key the
operator made; a payment on chain or over HTTP is another dependency with the same return, so
the routes do not change.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

# FastAPI reads the routes' annotations in this module, so its names are imported at run time
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from winnow.canonical import parse_json
from winnow.data import DataError, Row, make_row
from winnow.rounds import MAX_POSITIONS, RoundError, check_client_lot
from winnow.subnet.jobs import QueueFullError
from winnow.subnet.protocol import MAX_CURATE_BYTES, curate_bytes_bound

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from winnow.canonical import JSONValue
    from winnow.scoring import TaskType
    from winnow.subnet.api_keys import KeyBook
    from winnow.subnet.jobs import Job, JobStore

AUDIT_PATH = "/audit"
DOMAINS_PATH = "/domains"
# what the API reads of one body; whether the lot fits a curator's task is checked on its rows
MAX_LOT_BYTES = 8 * 1024 * 1024
LOT_FIELDS = frozenset({"task", "pick_size", "domain", "rows", "accepted"})
ROW_FIELDS = frozenset({"text", "label", "source"})
NO_STORE = {"Cache-Control": "no-store"}


@dataclass(frozen=True, slots=True)
class Payer:
    """Who sends a lot: the kind of payment and the name it carries."""

    kind: str
    name: str

    @property
    def id(self) -> str:
        """Return the name jobs are kept under, one per payer."""
        return f"{self.kind}:{self.name}"


def api_key_payer(keys: KeyBook) -> Callable[[Request], Awaitable[Payer]]:
    """Return the dependency that takes `Authorization: Bearer <key>` and names its payer."""

    async def payer(request: Request) -> Payer:
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        name = keys.check(key.strip()) if scheme.lower() == "bearer" and key.strip() else None
        if name is None:
            raise HTTPException(
                status_code=401,
                detail="send your API key as Authorization: Bearer <key>",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return Payer("api_key", name)

    return payer


class LotError(ValueError):
    """A lot the API refuses, with the status it answers."""

    def __init__(self, status: int, detail: str) -> None:
        """Keep the status and the message for the client."""
        super().__init__(detail)
        self.status, self.detail = status, detail


def read_lot(
    body: bytes, spec_bytes: Mapping[str, int]
) -> tuple[TaskType, int, str | None, tuple[Row, ...]]:
    """Check a lot as the client sent it: only the allowed fields, each of the right kind.

    `spec_bytes` bounds the examples each catalog domain adds to a type B task. A lot whose
    task, canaries included, could be larger than a curator reads is refused here, before it
    waits for a round.
    """
    if len(body) > MAX_LOT_BYTES:
        raise LotError(413, f"a lot is at most {MAX_LOT_BYTES} bytes of JSON")
    kind, size, domain, items = _lot_fields(body)
    rows = _lot_rows(items)
    try:
        check_client_lot(kind, rows, size, domain)
    except RoundError as exc:
        raise LotError(422, str(exc)) from None
    spec = 0 if domain is None else spec_bytes.get(domain)
    if spec is None:
        raise LotError(422, "this coordinator's pool has no examples of that domain")
    if curate_bytes_bound(kind, rows, domain, spec) > MAX_CURATE_BYTES:
        msg = "this lot is too large for a curator's task: send fewer or shorter rows"
        raise LotError(413, msg)
    return kind, size, domain, tuple(rows)


def _lot_fields(body: bytes) -> tuple[TaskType, int, str | None, list[JSONValue]]:
    try:
        obj = parse_json(body)
    except ValueError:
        raise LotError(400, "the body is not JSON") from None
    if not isinstance(obj, dict) or set(obj) != LOT_FIELDS:
        raise LotError(422, f"a lot has exactly these fields: {', '.join(sorted(LOT_FIELDS))}")
    if obj["accepted"] is not True:
        raise LotError(422, "accept the notice first: anonymous miners will see your rows")
    task, size, domain, items = obj["task"], obj["pick_size"], obj["domain"], obj["rows"]
    if task not in {"A", "B"}:
        raise LotError(422, "'task' must be A or B")
    if isinstance(size, bool) or not isinstance(size, int):
        raise LotError(422, "'pick_size' must be a whole number")
    if domain is not None and not isinstance(domain, str):
        raise LotError(422, "'domain' must be a string or null")
    if not isinstance(items, list):
        raise LotError(422, "'rows' must be a list")
    return cast("TaskType", task), size, domain, items


def _lot_rows(items: list[JSONValue]) -> list[Row]:
    if len(items) > MAX_POSITIONS:
        raise LotError(422, f"a lot has at most {MAX_POSITIONS} rows")
    rows: list[Row] = []
    for n, item in enumerate(items, start=1):
        if not isinstance(item, dict) or not set(item) <= ROW_FIELDS or "text" not in item:
            raise LotError(422, f"row {n} holds only 'text', and maybe 'label' and 'source'")
        try:
            rows.append(make_row(cast("dict[str, object]", item), n))
        except DataError as exc:
            raise LotError(422, str(exc)) from None
    return rows


def job_record(job: Job, result: dict[str, JSONValue] | None) -> dict[str, JSONValue]:
    """Return what a client may see of its own job: its state, and the result once done."""
    out: dict[str, JSONValue] = {
        "job": job.id,
        "state": job.state,
        "task": job.task,
        "rows": job.rows,
        "round": job.round,
        "reason": job.reason,
    }
    if job.state == "done":
        out["result"] = result
    return out


def add_client_routes(
    app: FastAPI,
    jobs: JobStore,
    payer: Callable[[Request], Awaitable[Payer]],
    spec_bytes: Mapping[str, int],
) -> None:
    """Add the client routes to the coordinator's app.

    `spec_bytes` names the domains a type B lot may take, the ones the pool has examples of.
    """
    catalog: list[JSONValue] = [*sorted(spec_bytes)]

    @app.get(DOMAINS_PATH, response_model=None)
    async def domains() -> dict[str, JSONValue]:
        return {"domains": catalog}

    @app.post(AUDIT_PATH, response_model=None)
    # Depends as a default: an Annotated string annotation could not see this local `payer`
    async def audit(request: Request, who: Payer = Depends(payer)) -> JSONResponse:  # noqa: B008, FAST002
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_LOT_BYTES:
                break  # read_lot answers 413 without reading the rest
        try:
            # parsing a large lot takes CPU: off the loop that runs the rounds
            task, size, domain, rows = await asyncio.to_thread(read_lot, bytes(body), spec_bytes)
            job = await asyncio.to_thread(jobs.add, who.id, task, size, domain, rows)
        except LotError as exc:
            raise HTTPException(status_code=exc.status, detail=exc.detail) from None
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from None
        return JSONResponse(job_record(job, None), status_code=202, headers=NO_STORE)

    @app.get(AUDIT_PATH + "/{job_id}", response_model=None)
    async def follow(job_id: str, who: Payer = Depends(payer)) -> JSONResponse:  # noqa: B008, FAST002
        job = jobs.get(job_id, who.id)
        if job is None:
            # another payer's job and no job look the same
            raise HTTPException(status_code=404, detail="no job with that id for this key")
        result = jobs.result(job.id) if job.state == "done" else None
        return JSONResponse(job_record(job, result), headers=NO_STORE)
