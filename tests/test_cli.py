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
from winnow.hygiene.canaries import CanaryKind
from winnow.receipt import make_receipt, round_from_json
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
from winnow.scoring import prepare

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from winnow.canonical import JSONValue
    from winnow.rounds import Draft, Sealed

KEY = "wnw_" + "k" * 43
JOB = "a" * 32
POOL_TEXTS = [f"c0 example {i} with some words" for i in range(200)]
SIZES = replace(DEFAULT_SIZES, b_domains=("c0",), b_spec=20, b_reserve=60, b_exam=20)


def first_rows(_: Sealed, size: int) -> list[int]:
    """Pick the first rows of the batch, all of them the client's."""
    return list(range(size))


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
    # the common rows the curator picks, given the sealed round and the size asked
    pick: Callable[[Sealed, int], list[int]] = first_rows
    # what a dishonest coordinator changes in the result before sending it
    tamper: Callable[[dict[str, JSONValue]], None] | None = None
    # rows a dishonest coordinator leaves out of the round before its header goes on chain
    drop_rows: int = 0
    # the lot is kept, then the answer never reaches the client
    lose_reply: bool = False
    # a status the service refuses the lot with, keeping nothing
    refuse: int | None = None

    def play(self, body: dict[str, JSONValue]) -> None:
        """Draw, close and score the round of this lot, and keep what the client gets."""
        items = cast("list[dict[str, object]]", body["rows"])
        rows = [make_row(item, n) for n, item in enumerate(items, start=1)][self.drop_rows :]
        size = cast("int", body["pick_size"])
        draft: Draft
        if body["task"] == "A":
            draft = draw_client_a(0, ROUND_SECRET, rows, size)
        else:
            pool = Pool.build([Row(t, "c0", "2025-07") for t in POOL_TEXTS])
            draft = draw_client_b(
                pool, 0, ROUND_SECRET, rows, pick_size=size, domain="c0", sizes=SIZES
            )
        sealed = open_round(draft, ROUND_SECRET, SEED_PULSE)
        closed = close_round(sealed, {"hk-a": (60, self.pick(sealed, size))})
        result = score(closed)
        file = published(closed, result, ChainPlace(831, "hk-validator", CLOSE_BLOCK + 21))
        self.result = json.loads(canonical_json(client_delivery(closed, result, file)))
        if self.tamper is not None:
            self.tamper(self.result)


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
        if service.refuse is not None:
            self._json(service.refuse, {"detail": "the lot is refused"})
            return
        service.keys_seen.append(self.headers.get("Authorization"))
        service.posted.append(body)
        service.play(body)
        if service.lose_reply:
            self.close_connection = True
            return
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
    assert "no_coreset" not in report
    assert report["your_exam"]["exam_rows"] + report["your_exam"]["exam_removed"] == 120
    assert "winnow.subnet.recompute" in report["chain_check"][0]
    for name in ("receipt.json", "round.json", "published.json", "coreset.jsonl", "job.json"):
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


def test_a_refused_notice_keeps_nothing_so_an_edited_batch_goes_as_it_is_now(
    service: tuple[Service, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    lot = labeled_lot(tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert cli.main(["audit", str(lot), "--size", "300"]) == cli.MISMATCH
    assert not (tmp_path / "lot.winnow").exists()
    lines = lot.read_text("utf-8").splitlines()
    removed = json.loads(lines[0])["text"]
    lot.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    assert cli.main(["audit", str(lot), "--size", "300", "--yes"]) == cli.MATCH
    [body] = state.posted
    texts = {cast("dict[str, str]", row)["text"] for row in cast("list[JSONValue]", body["rows"])}
    exam = (tmp_path / "lot.winnow" / "exam.jsonl").read_text("utf-8")
    assert removed not in texts
    assert removed not in exam


def test_a_batch_changed_after_a_failed_job_is_not_sent_in_its_place(
    service: tuple[Service, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    lot = labeled_lot(tmp_path)
    state.states = ["failed"]
    assert cli.main(["audit", str(lot), "--size", "300", "--yes"]) == cli.MISMATCH
    capsys.readouterr()
    as_b = ["audit", str(lot), "--type", "B", "--domain", "c0", "--size", "300", "--yes"]
    assert cli.main(as_b) == cli.BAD_INPUT
    lines = lot.read_text("utf-8").splitlines()
    lot.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    assert cli.main(["audit", str(lot), "--size", "300", "--yes"]) == cli.BAD_INPUT
    assert "--out" in capsys.readouterr().err
    assert len(state.posted) == 1


def sent_texts(body: dict[str, JSONValue]) -> set[str]:
    return {cast("dict[str, str]", row)["text"] for row in cast("list[JSONValue]", body["rows"])}


def test_a_lost_answer_sends_the_same_rows_again_so_no_exam_row_reaches_the_service(
    service: tuple[Service, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    lot = labeled_lot(tmp_path)
    state.lose_reply = True
    assert cli.main(["audit", str(lot), "--size", "300", "--yes"]) == cli.BAD_INPUT
    state.lose_reply = False
    assert cli.main(["audit", str(lot), "--size", "300", "--yes"]) == cli.MATCH
    first, second = state.posted
    assert first == second
    lines = (tmp_path / "lot.winnow" / "exam.jsonl").read_text("utf-8").splitlines()
    exam = {json.loads(line)["text"] for line in lines}
    assert len(exam) == 120
    assert not exam & (sent_texts(first) | sent_texts(second))


def test_a_lot_the_service_refused_keeps_nothing_so_the_fixed_batch_goes_as_it_is(
    service: tuple[Service, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    lot = labeled_lot(tmp_path)
    state.refuse = 422
    assert cli.main(["audit", str(lot), "--size", "300", "--yes"]) == cli.BAD_INPUT
    assert not (tmp_path / "lot.winnow" / "sent.jsonl").exists()
    assert not (tmp_path / "lot.winnow" / "exam.jsonl").exists()
    lines = lot.read_text("utf-8").splitlines()
    removed = json.loads(lines[0])["text"]
    lot.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    state.refuse = None
    assert cli.main(["audit", str(lot), "--size", "300", "--yes"]) == cli.MATCH
    [body] = state.posted
    assert removed not in sent_texts(body)


@pytest.mark.parametrize("task", ["A", "B"])
def test_a_round_that_left_out_some_of_the_sent_rows_is_a_mismatch(
    task: str,
    service: tuple[Service, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    state.drop_rows = 1
    if task == "A":
        args = ["audit", str(labeled_lot(tmp_path)), "--size", "300", "--yes"]
    else:
        rows = [Row(f"text {i} about c0 and other words") for i in range(1_001)]
        lot = write_lot(tmp_path / "b.jsonl", rows)
        args = ["audit", str(lot), "--type", "B", "--domain", "c0", "--size", "200", "--yes"]
    assert cli.main(args) == cli.MISMATCH
    out = capsys.readouterr().out
    report = json.loads(out[out.index("{") :])
    assert report["differences"] == ["published.json does not hold the rows you sent"]


def near_dups_in_the_pick(sealed: Sealed, size: int) -> list[int]:
    """Pick 10 near-duplicate canaries with the client's rows."""
    near = [c for c, mark in enumerate(sealed.marks) if mark == CanaryKind.NEAR_DUP][:10]
    return [*range(size - len(near)), *near]


def test_the_coreset_holds_only_the_clients_rows_when_the_pick_let_canaries_in(
    service: tuple[Service, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    state.pick = near_dups_in_the_pick
    assert cli.main(["audit", str(labeled_lot(tmp_path)), "--size", "300", "--yes"]) == cli.MATCH
    out = capsys.readouterr().out
    report = json.loads(out[out.index("{") :])
    assert report["coreset_rows"] == 290
    assert report["hygiene"]["canaries_let_in"] == {"near_dup": 10}
    assert report["your_exam"]["exam_rows"] > 0


def test_a_round_that_gave_no_subset_exits_with_1_and_says_why(
    service: tuple[Service, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, url = service
    log_in(url, monkeypatch)
    state.pick = lambda _, size: list(range(size - 1))
    assert cli.main(["audit", str(labeled_lot(tmp_path)), "--size", "300", "--yes"]) == cli.MISMATCH
    out = capsys.readouterr().out
    report = json.loads(out[out.index("{") :])
    assert report["match"] is True
    assert report["coreset_rows"] == 0
    assert report["no_coreset"]


def _receipt_for(view_file: dict[str, JSONValue], receipt: dict[str, JSONValue]) -> JSONValue:
    # a receipt that recomputes from the view it came with, for a curator who did not win
    rnd = round_from_json(view_file)
    positions = cast("list[int]", receipt["positions"])
    return make_receipt(prepare(rnd), view_file, str(receipt["hotkey"]), positions)


@pytest.mark.parametrize("change", ["scores", "receipt", "index"])
def test_a_result_the_published_file_does_not_give_is_a_mismatch(
    change: str,
    service: tuple[Service, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, url = service
    log_in(url, monkeypatch)

    def tamper(result: dict[str, JSONValue]) -> None:
        file = cast("dict[str, JSONValue]", result["published"])
        if change == "scores":
            scores = cast("dict[str, dict[str, dict[str, JSONValue]]]", file["scores"])
            scores["curators"]["hk-a"]["score"] = 0.99
        elif change == "index":
            file["index"] = 7
        else:
            view_file = cast("dict[str, JSONValue]", result["round_file"])
            receipt = cast("dict[str, JSONValue]", result["receipt"])
            other = {**receipt, "hotkey": "hk-b"}
            result["receipt"] = json.loads(canonical_json(_receipt_for(view_file, other)))

    state.tamper = tamper
    assert cli.main(["audit", str(labeled_lot(tmp_path)), "--size", "300", "--yes"]) == cli.MISMATCH
    out = capsys.readouterr().out
    report = json.loads(out[out.index("{") :])
    assert report["match"] is False
    assert report["differences"]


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
