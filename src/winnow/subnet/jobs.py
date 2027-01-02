"""Client lots waiting for a round, kept on disk so a restart never loses an accepted one.

Each job is a folder: `job.json` with its state, `rows.jsonl` with the client's rows and, once
its round closes, `result.json` with the receipt and the round file. A job leaves the disk, rows
and all, a week after it is done or failed.
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
import time
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Literal, cast

from winnow.canonical import parse_json, row_record
from winnow.data import Row, make_row

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from winnow.canonical import JSONValue
    from winnow.scoring import TaskType

State = Literal["queued", "running", "done", "failed"]

MAX_PER_PAYER = 3
MAX_JOBS = 50
MAX_TRIES = 2
KEEP_SECONDS = 7 * 24 * 3600
_ID = re.compile(r"[0-9a-f]{32}")


class QueueFullError(Exception):
    """No room for one more job: for this payer, or for anyone."""


@dataclass(frozen=True, slots=True)
class Job:
    """A client's lot and where it stands."""

    id: str
    payer: str
    task: TaskType
    pick_size: int
    domain: str | None
    rows: int
    state: State
    created: float
    round: int | None = None
    tries: int = 0
    finished: float | None = None
    reason: str | None = None


def _write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class JobStore:
    """The queue of client jobs in one folder; every method is safe to call from any thread."""

    def __init__(
        self,
        folder: Path,
        *,
        max_per_payer: int = MAX_PER_PAYER,
        max_jobs: int = MAX_JOBS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Keep the jobs in `folder`; the caps count jobs that are queued or running."""
        self.folder = folder
        self.max_per_payer, self.max_jobs, self.clock = max_per_payer, max_jobs, clock
        self._lock = threading.Lock()

    def _dir(self, job_id: str) -> Path | None:
        # an id is checked before it names a folder, so no path leaves the queue
        return self.folder / job_id if _ID.fullmatch(job_id) else None

    def _read(self, job_id: str) -> Job | None:
        folder = self._dir(job_id)
        if folder is None or not (folder / "job.json").is_file():
            return None
        obj = cast("dict[str, JSONValue]", parse_json((folder / "job.json").read_bytes()))
        return Job(**cast("dict[str, object]", obj))  # type: ignore[arg-type] # fields written by _save

    def _save(self, job: Job) -> None:
        folder = self.folder / job.id
        folder.mkdir(parents=True, exist_ok=True)
        _write(folder / "job.json", json.dumps(asdict(job), sort_keys=True) + "\n")

    def _all(self) -> list[Job]:
        if not self.folder.is_dir():
            return []
        found = (self._read(p.name) for p in self.folder.iterdir() if p.is_dir())
        return sorted((job for job in found if job is not None), key=lambda j: (j.created, j.id))

    def add(
        self, payer: str, task: TaskType, pick_size: int, domain: str | None, rows: Sequence[Row]
    ) -> Job:
        """Queue a lot; its rows reach the disk before the job exists, so none is half written."""
        with self._lock:
            live = [job for job in self._all() if job.state in {"queued", "running"}]
            if sum(job.payer == payer for job in live) >= self.max_per_payer:
                msg = f"at most {self.max_per_payer} lots wait at once for each key"
                raise QueueFullError(msg)
            if len(live) >= self.max_jobs:
                msg = "the queue is full; try again after the next round"
                raise QueueFullError(msg)
            job = Job(
                secrets.token_hex(16),
                payer,
                task,
                pick_size,
                domain,
                len(rows),
                "queued",
                self.clock(),
            )
            folder = self.folder / job.id
            folder.mkdir(parents=True)
            lines = (json.dumps(row_record(row), sort_keys=True) for row in rows)
            _write(folder / "rows.jsonl", "".join(f"{line}\n" for line in lines))
            self._save(job)
            return job

    def get(self, job_id: str, payer: str) -> Job | None:
        """Return a job only to the payer that sent it; any other caller learns nothing."""
        with self._lock:
            job = self._read(job_id)
        return job if job is not None and job.payer == payer else None

    def rows(self, job_id: str) -> tuple[Row, ...]:
        """Return the rows of a job, as the client sent them."""
        folder = self._dir(job_id)
        if folder is None:
            msg = "not a job id"
            raise KeyError(msg)
        text = (folder / "rows.jsonl").read_text(encoding="utf-8")
        return tuple(
            make_row(cast("dict[str, object]", parse_json(line)), n)
            for n, line in enumerate(text.splitlines(), start=1)
        )

    def next_queued(self) -> Job | None:
        """Return the oldest queued job."""
        with self._lock:
            return next((job for job in self._all() if job.state == "queued"), None)

    def start(self, job_id: str, index: int) -> Job:
        """Mark a job as taken by round `index`, before that round goes on chain."""
        with self._lock:
            job = self._need(job_id)
            job = replace(job, state="running", round=index, tries=job.tries + 1)
            self._save(job)
            return job

    def finish(self, job_id: str, result: dict[str, JSONValue]) -> Job:
        """Write the result, then mark the job done: a done job always has its result."""
        with self._lock:
            job = self._need(job_id)
            _write(self.folder / job.id / "result.json", json.dumps(result, sort_keys=True) + "\n")
            job = replace(job, state="done", finished=self.clock(), reason=None)
            self._save(job)
            return job

    def fail(self, job_id: str, reason: str) -> Job:
        """Put a job whose round failed back in the queue, or fail it after its last try."""
        with self._lock:
            job = self._retry(self._need(job_id), reason)
            self._save(job)
            return job

    def _retry(self, job: Job, reason: str) -> Job:
        # every start counts one try, whether its round failed or a restart cut it
        if job.tries < MAX_TRIES:
            return replace(job, state="queued", round=None, reason=reason)
        return replace(job, state="failed", finished=self.clock(), reason=reason)

    def result(self, job_id: str) -> dict[str, JSONValue] | None:
        """Return a done job's receipt and round file."""
        folder = self._dir(job_id)
        path = None if folder is None else folder / "result.json"
        if path is None or not path.is_file():
            return None
        return cast("dict[str, JSONValue]", parse_json(path.read_bytes()))

    def recover(self) -> list[Job]:
        """At start, retry every job a stopped round held, as a failed round would be."""
        with self._lock:
            back = [
                self._retry(job, "the validator restarted during its round")
                for job in self._all()
                if job.state == "running"
            ]
            for job in back:
                self._save(job)
            return back

    def sweep(self, keep_seconds: float = KEEP_SECONDS) -> list[str]:
        """Delete jobs done or failed more than `keep_seconds` ago, with the client's rows."""
        with self._lock:
            now = self.clock()
            old = [
                job.id
                for job in self._all()
                if job.finished is not None and now - job.finished > keep_seconds
            ]
            for job_id in old:
                shutil.rmtree(self.folder / job_id)
            return old

    def _need(self, job_id: str) -> Job:
        job = self._read(job_id)
        if job is None:
            msg = f"no job {job_id}"
            raise KeyError(msg)
        return job
