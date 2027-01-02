from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from winnow.data import Row
from winnow.subnet.api_keys import KEY_PREFIX, KeyBook, KeyNameError
from winnow.subnet.jobs import KEEP_SECONDS, MAX_TRIES, JobStore, QueueFullError

if TYPE_CHECKING:
    from pathlib import Path


class Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        """Start at a fixed time."""
        self.now = 1_000.0

    def __call__(self) -> float:
        """Return the time the test set."""
        return self.now


ROWS = (Row("first row", "billing", "2025-06"), Row("second row", "repair"))


def store(tmp_path: Path, clock: Clock | None = None, **caps: int) -> JobStore:
    return JobStore(tmp_path / "jobs", clock=clock or Clock(), **caps)


def test_a_queued_job_keeps_the_clients_rows_and_choices(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    job = jobs.add("api_key:ana", "A", 1, None, ROWS)
    assert (job.state, job.rows, job.round, job.tries) == ("queued", 2, None, 0)
    assert jobs.rows(job.id) == ROWS
    assert jobs.get(job.id, "api_key:ana") == job
    assert jobs.next_queued() == job


def test_a_job_is_hidden_from_every_other_payer_and_from_a_made_up_id(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    job = jobs.add("api_key:ana", "A", 1, None, ROWS)
    assert jobs.get(job.id, "api_key:bob") is None
    assert jobs.get("0" * 32, "api_key:ana") is None
    assert jobs.get("../jobs", "api_key:ana") is None
    with pytest.raises(KeyError):
        jobs.rows("../../etc")


def test_a_job_goes_from_queued_to_running_to_done_with_its_result(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    job = jobs.add("api_key:ana", "B", 1, "r/AITAH", ROWS)
    assert jobs.start(job.id, 9).state == "running"
    assert jobs.next_queued() is None
    assert jobs.result(job.id) is None
    done = jobs.finish(job.id, {"receipt": {"hotkey": "hk"}})
    assert (done.state, done.round, done.finished) == ("done", 9, 1_000.0)
    assert jobs.result(job.id) == {"receipt": {"hotkey": "hk"}}


def test_a_failed_round_gives_the_job_one_more_try_then_fails_it(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    job = jobs.add("api_key:ana", "A", 1, None, ROWS)
    for attempt in range(1, MAX_TRIES + 1):
        jobs.start(job.id, attempt)
        job = jobs.fail(job.id, "drand did not reach the chain")
    assert (job.state, job.tries, job.reason) == ("failed", 2, "drand did not reach the chain")
    assert jobs.next_queued() is None


def test_a_restart_puts_back_the_job_a_stopped_round_held(tmp_path: Path) -> None:
    jobs = store(tmp_path)
    job = jobs.add("api_key:ana", "A", 1, None, ROWS)
    jobs.start(job.id, 4)
    again = store(tmp_path)
    assert [j.id for j in again.recover()] == [job.id]
    back = again.next_queued()
    assert back is not None
    assert (back.state, back.round, back.tries) == ("queued", None, 1)


def test_a_restart_counts_the_try_it_cut_so_a_lot_that_stops_the_validator_ends(
    tmp_path: Path,
) -> None:
    jobs = store(tmp_path)
    job = jobs.add("api_key:ana", "A", 1, None, ROWS)
    for attempt in range(1, MAX_TRIES + 1):
        jobs.start(job.id, attempt)
        [job] = store(tmp_path).recover()
    assert (job.state, job.tries) == ("failed", MAX_TRIES)
    assert job.reason == "the validator restarted during its round"
    assert jobs.next_queued() is None
    assert store(tmp_path).recover() == []


def test_the_oldest_queued_job_goes_first(tmp_path: Path) -> None:
    clock = Clock()
    jobs = store(tmp_path, clock)
    first = jobs.add("api_key:ana", "A", 1, None, ROWS)
    clock.now += 1
    jobs.add("api_key:bob", "A", 1, None, ROWS)
    assert jobs.next_queued() == first


def test_each_payer_may_have_its_cap_of_jobs_waiting_and_not_one_more(tmp_path: Path) -> None:
    jobs = store(tmp_path, max_per_payer=3)
    for _ in range(3):
        jobs.add("api_key:ana", "A", 1, None, ROWS)
    with pytest.raises(QueueFullError, match="each key"):
        jobs.add("api_key:ana", "A", 1, None, ROWS)
    jobs.add("api_key:bob", "A", 1, None, ROWS)


def test_the_queue_takes_its_cap_of_jobs_and_not_one_more(tmp_path: Path) -> None:
    jobs = store(tmp_path, max_per_payer=10, max_jobs=4)
    for name in "abcd":
        jobs.add(f"api_key:{name}", "A", 1, None, ROWS)
    with pytest.raises(QueueFullError, match="queue is full"):
        jobs.add("api_key:e", "A", 1, None, ROWS)


def test_a_finished_job_frees_its_place(tmp_path: Path) -> None:
    jobs = store(tmp_path, max_per_payer=1)
    job = jobs.add("api_key:ana", "A", 1, None, ROWS)
    jobs.start(job.id, 0)
    jobs.finish(job.id, {})
    jobs.add("api_key:ana", "A", 1, None, ROWS)


def test_a_week_after_it_ends_a_job_and_the_clients_rows_leave_the_disk(tmp_path: Path) -> None:
    clock = Clock()
    jobs = store(tmp_path, clock)
    done = jobs.add("api_key:ana", "A", 1, None, ROWS)
    jobs.start(done.id, 0)
    jobs.finish(done.id, {})
    waiting = jobs.add("api_key:ana", "A", 1, None, ROWS)
    clock.now += KEEP_SECONDS
    assert jobs.sweep() == []
    clock.now += 1
    assert jobs.sweep() == [done.id]
    assert not (tmp_path / "jobs" / done.id).exists()
    assert jobs.get(waiting.id, "api_key:ana") is not None


# API keys


def test_a_key_is_shown_once_and_only_its_hash_is_kept(tmp_path: Path) -> None:
    book = KeyBook(tmp_path / "keys.json")
    key = book.new("ana")
    assert key.startswith(KEY_PREFIX)
    assert len(key) > 40
    text = (tmp_path / "keys.json").read_text(encoding="utf-8")
    assert key not in text
    assert set(json.loads(text)) == {"ana"}
    assert book.check(key) == "ana"
    assert book.check(key + "x") is None
    assert book.check("") is None


def test_a_revoked_key_stops_working_without_a_restart(tmp_path: Path) -> None:
    book = KeyBook(tmp_path / "keys.json")
    key = book.new("ana")
    other = KeyBook(tmp_path / "keys.json")
    assert other.revoke("ana")
    assert book.check(key) is None
    assert not other.revoke("ana")
    assert book.names() == []


@pytest.mark.parametrize("name", ["", "-lead", "a b", "a/b", "x" * 65, "ana\n"])
def test_a_key_name_outside_the_allowed_letters_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(KeyNameError):
        KeyBook(tmp_path / "keys.json").new(name)


def test_a_name_with_a_key_needs_a_revoke_before_a_new_one(tmp_path: Path) -> None:
    book = KeyBook(tmp_path / "keys.json")
    book.new("ana")
    with pytest.raises(KeyNameError, match="already"):
        book.new("ana")
