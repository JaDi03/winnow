from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, ClassVar, cast

import pytest
from conftest import CLOSE_BLOCK, ROUND_SECRET, SEED_PULSE, close_round, draft_a, make_labeled

from winnow import cli
from winnow.canonical import canonical_json, row_record
from winnow.data import Row, make_row
from winnow.rounds import (
    DEFAULT_SIZES,
    ChainPlace,
    Pool,
    client_delivery,
    draw_client_a,
    draw_client_b,
    open_round,
    published,
    registry_row,
    score,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from winnow.canonical import JSONValue
    from winnow.rounds import Draft

KEY = "wnw_" + "k" * 43
JOB = "a" * 32
POOL_TEXTS = [f"c0 example {i} with some words" for i in range(200)]
SIZES = replace(DEFAULT_SIZES, b_domains=("c0",), b_spec=20, b_reserve=60, b_exam=20)


@dataclass
class Service:
    """A coordinator in memory: it plays a real client round with the rows it gets."""

    posted: list[dict[str, JSONValue]] = field(default_factory=list)
    keys_seen: list[str | None] = field(default_factory=list)
    states: list[str] = field(default_factory=lambda: ["queued", "running", "done"])
    result: dict[str, JSONValue] | None = None
    files: dict[str, bytes] = field(default_factory=dict)
    redirect: bool = False
    stolen: list[str | None] = field(default_factory=list)

    def play(self, body: dict[str, JSONValue]) -> None:
        """Draw, close and score the round of this lot, and keep what the client gets."""
        items = cast("list[dict[str, object]]", body["rows"])
        rows = [make_row(item, n) for n, item in enumerate(items, start=1)]
        size = cast("int", body["pick_size"])
        draft: Draft
        if body["task"] == "A":
            draft = draw_client_a(0, ROUND_SECRET, rows, size)
        else:
            pool = Pool.build([Row(t, "c0", "2025-07") for t in POOL_TEXTS])
            draft = draw_client_b(
                pool, 0, ROUND_SECRET, rows, pick_size=size, domain="c0", sizes=SIZES
            )
        closed = close_round(
            open_round(draft, ROUND_SECRET, SEED_PULSE), {"hk-a": (60, range(size))}
        )
        delivery = client_delivery(closed, score(closed))
        self.result = json.loads(canonical_json(delivery))


class Handler(BaseHTTPRequestHandler):
    """The routes of the service in memory."""

    service: ClassVar[Service]

    def log_message(self, *_: object) -> None:
        """Keep the test output quiet."""

    def _send(self, status: int, payload: bytes, headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, status: int, obj: JSONValue) -> None:
        self._send(status, json.dumps(obj).encode())

    def do_GET(self) -> None:
        """Answer the routes the CLI reads."""
        service = self.service
        if self.path == "/stolen":
            service.stolen.append(self.headers.get("Authorization"))
            self._json(200, {})
        elif self.path == "/domains":
            self._json(200, {"domains": ["c0"]})
        elif self.path == f"/audit/{JOB}":
            service.keys_seen.append(self.headers.get("Authorization"))
            state = service.states.pop(0) if len(service.states) > 1 else service.states[0]
            job: dict[str, JSONValue] = {"job": JOB, "state": state, "round": 0, "reason": None}
            if state == "failed":
                job["reason"] = "its round could not finish"
            if state == "done":
                job["result"] = service.result
            self._json(200, job)
        elif self.path in service.files:
            self._send(200, service.files[self.path])
        else:
            self._json(404, {"detail": "not found"})

    def do_POST(self) -> None:
        """Take a lot, as the coordinator does."""
        service = self.service
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if service.redirect:
            self._send(307, b"{}", {"Location": "/stolen"})
            return
        service.keys_seen.append(self.headers.get("Authorization"))
        service.posted.append(body)
        service.play(body)
        self._json(202, {"job": JOB, "state": "queued", "round": None})


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Service, str]]:
    state = Service()
    handler = type("Bound", (Handler,), {"service": state})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("APPDATA", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(cli, "POLL_SECONDS", 0.0)
    try:
        yield state, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def log_in(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("getpass.getpass", lambda _: KEY)
    assert cli.main(["login", url]) == cli.MATCH


def write_lot(path: Path, rows: list[Row]) -> Path:
    path.write_text("".join(json.dumps(row_record(r)) + "\n" for r in rows), encoding="utf-8")
    return path


def labeled_lot(tmp_path: Path) -> Path:
    data = make_labeled(7, clean=1_000, mislabeled=200)
    rows = [Row(t, lab, "feed-1") for t, lab in zip(data.texts, data.labels, strict=True)]
    return write_lot(tmp_path / "lot.jsonl", rows)


def test_login_keeps_the_key_for_this_user_only_and_never_prints_it(
    service: tuple[Service, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, url = service
    log_in(url + "/", monkeypatch)
    shown = capsys.readouterr()
    assert KEY not in shown.out + shown.err
    saved = json.loads(cli.config_path().read_text("utf-8"))
    assert saved == {"server": url, "key": KEY}
    if os.name != "nt":
        assert cli.config_path().stat().st_mode & 0o777 == 0o600
    assert cli.main(["login", "ftp://nowhere"]) == cli.BAD_INPUT


def test_a_type_a_audit_keeps_the_exam_home_and_checks_a_real_receipt(
    service: tuple[Service, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    lot = labeled_lot(tmp_path)
    assert cli.main(["audit", str(lot), "--size", "300", "--yes"]) == cli.MATCH
    shown = capsys.readouterr()
    assert KEY not in shown.out + shown.err
    folder = tmp_path / "lot.winnow"
    lines = (folder / "exam.jsonl").read_text("utf-8").splitlines()
    exam = {json.loads(line)["text"] for line in lines}
    [body] = state.posted
    sent = {cast("dict[str, str]", row)["text"] for row in cast("list[JSONValue]", body["rows"])}
    assert len(exam) == 120
    assert len(sent) == 1_080
    assert not exam & sent
    assert set(body) == {"task", "pick_size", "domain", "rows", "accepted"}
    assert state.keys_seen
    assert set(state.keys_seen) == {f"Bearer {KEY}"}
    report = json.loads(shown.out[shown.out.index("{") :])
    assert report["match"] is True
    assert report["coreset_rows"] == 300
    assert report["your_exam"]["exam_rows"] + report["your_exam"]["exam_removed"] == 120
    for name in ("receipt.json", "round.json", "coreset.jsonl", "job.json", "sent.jsonl"):
        assert (folder / name).is_file()
    again = cli.main(["audit", str(lot), "--size", "300", "--yes"])
    assert again == cli.BAD_INPUT
    assert f"--job {JOB}" in capsys.readouterr().err


def test_a_type_b_audit_sends_no_labels_and_checks_the_receipt(
    service: tuple[Service, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    rows = [Row(f"text {i} about c0 and other words", "ignored") for i in range(1_000)]
    lot = write_lot(tmp_path / "b.jsonl", rows)
    wrong = ["audit", str(lot), "--type", "B", "--domain", "r/none", "--size", "200", "--yes"]
    assert cli.main(wrong) == cli.BAD_INPUT
    assert "c0" in capsys.readouterr().err
    args = ["audit", str(lot), "--type", "B", "--domain", "c0", "--size", "200", "--yes"]
    assert cli.main(args) == cli.MATCH
    [body] = state.posted
    assert all(row["label"] is None for row in cast("list[dict[str, JSONValue]]", body["rows"]))
    assert not (tmp_path / "b.winnow" / "exam.jsonl").exists()
    out = capsys.readouterr().out
    report = json.loads(out[out.index("{") :])
    assert report["match"] is True


def test_a_stopped_wait_picks_up_again_with_the_job_id(
    service: tuple[Service, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    lot = labeled_lot(tmp_path)
    state.states = ["queued"]

    def stop(_: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("time.sleep", stop)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["audit", str(lot), "--size", "300", "--yes"])
    assert json.loads((tmp_path / "lot.winnow" / "job.json").read_text("utf-8"))["job"] == JOB
    state.states = ["running", "done"]
    monkeypatch.setattr("time.sleep", lambda _: None)
    assert cli.main(["audit", str(lot), "--size", "300", "--job", "b" * 32]) == cli.BAD_INPUT
    assert cli.main(["audit", str(lot), "--size", "300", "--job", JOB]) == cli.MATCH
    assert len(state.posted) == 1


def test_a_failed_job_says_why_and_a_refused_notice_sends_nothing(
    service: tuple[Service, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    lot = labeled_lot(tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert cli.main(["audit", str(lot), "--size", "300"]) == cli.MISMATCH
    assert state.posted == []
    state.states = ["failed"]
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    assert cli.main(["audit", str(lot), "--size", "300"]) == cli.MISMATCH
    assert "its round could not finish" in capsys.readouterr().err
    # the batch goes again after a failed job, with the same rows and the same exam kept back
    state.states = ["done"]
    assert cli.main(["audit", str(lot), "--size", "300", "--yes"]) == cli.MATCH
    first, second = state.posted
    assert first == second


def test_a_redirect_never_carries_the_key_elsewhere(
    service: tuple[Service, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    state.redirect = True
    sent = cli.main(["audit", str(labeled_lot(tmp_path)), "--size", "300", "--yes"])
    assert sent == cli.BAD_INPUT
    assert state.stolen == []


def publish_rounds(state: Service) -> dict[str, JSONValue]:
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE)
    closed = close_round(sealed, {"hk-a": (60, range(200))})
    result = score(closed)
    obj = published(closed, result, ChainPlace(831, "hk-validator", CLOSE_BLOCK + 21))
    line = registry_row(closed, result)
    client = {**line, "index": 1, "client": True}
    state.files["/rounds"] = json.dumps({"rounds": [0, 1]}).encode()
    state.files["/rounds/registry"] = (json.dumps(line) + "\n" + json.dumps(client) + "\n").encode()
    state.files["/rounds/0"] = canonical_json(obj)
    return obj


def test_verify_round_matches_a_published_round_and_catches_a_changed_number(
    service: tuple[Service, str], capsys: pytest.CaptureFixture[str]
) -> None:
    state, url = service
    obj = publish_rounds(state)
    assert cli.main(["verify", "--round", "0", "--server", url]) == cli.MATCH
    report = json.loads(capsys.readouterr().out)
    assert report["rounds"][0]["match"] is True
    assert report["rounds"][0]["registry_checked"] is True
    assert "not against the chain" in report["checked"]
    scores = cast("dict[str, dict[str, dict[str, JSONValue]]]", obj["scores"])
    scores["curators"]["hk-a"] = {**scores["curators"]["hk-a"], "score": 0.99}
    state.files["/rounds/0"] = canonical_json(obj)
    assert cli.main(["verify", "--round", "0", "--server", url]) == cli.MISMATCH


def test_verify_all_skips_client_rounds_and_says_so(
    service: tuple[Service, str], capsys: pytest.CaptureFixture[str]
) -> None:
    state, url = service
    publish_rounds(state)
    assert cli.main(["verify", "--all", "--server", url]) == cli.MATCH
    rounds = json.loads(capsys.readouterr().out)["rounds"]
    assert rounds[0]["match"] is True
    assert rounds[1] == {"round": 1, "skipped": "a client round is not public"}


def test_verify_a_receipt_from_its_files(capsys: pytest.CaptureFixture[str]) -> None:
    fixtures = "tests/fixtures/"
    args = ["verify", fixtures + "round_a.json", fixtures + "receipt_a.json"]
    assert cli.main(args) == cli.MATCH
    assert json.loads(capsys.readouterr().out)["match"] is True
    assert cli.main(["verify"]) == cli.BAD_INPUT


def test_domains_lists_what_the_service_serves(
    service: tuple[Service, str], capsys: pytest.CaptureFixture[str]
) -> None:
    _, url = service
    assert cli.main(["domains", "--server", url]) == cli.MATCH
    assert capsys.readouterr().out == "c0\n"
