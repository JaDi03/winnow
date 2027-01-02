"""winnow: send a text batch to the Winnow subnet and check every receipt yourself.

Commands:
  login    save the service address and your API key
  audit    send a batch, wait for its round and check the receipt
  verify   recompute a receipt, or the subnet's published rounds
  domains  list the domains a type B batch can target

It uses only the standard library to talk to the service, so it runs on Windows, macOS and
Linux without the subnet's SDK. A type A exam never leaves this machine.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, cast

from winnow.canonical import row_record
from winnow.data import DataError, Row, load_batch, make_row
from winnow.judge import client_differences, measure_local, registry_lines, subnet_report
from winnow.receipt import ReceiptError, check_receipt, read_json
from winnow.rounds import DEFAULT_SIZES, RoundError, check_client_lot

if TYPE_CHECKING:
    from collections.abc import Sequence

    from winnow.canonical import JSONValue
    from winnow.scoring import TaskType

MATCH, MISMATCH, BAD_INPUT = 0, 1, 2
POLL_SECONDS = 60.0
TIMEOUT_SECONDS = 120.0
EXAM_SHARE = 0.1
# the reference price shown before sending; nothing is charged with an API key
PRICE_PER_100K_ROWS = 5.0
_MIB = 1024 * 1024
MAX_JOB_BYTES = 64 * _MIB
MAX_ROUND_BYTES = 16 * _MIB
MAX_REGISTRY_BYTES = 64 * _MIB
MAX_SMALL_BYTES = 1 * _MIB
JOB_ID = re.compile(r"[0-9a-f]{32}")
# the HTTP statuses of a request the service refused before keeping anything
REFUSED = range(400, 500)
NOTICE = (
    "Anonymous miners on the subnet will see the {sent} rows you send, and validators with a "
    "permit will see the round. Send nothing you cannot share with strangers."
)


class CliError(Exception):
    """A failure the CLI reports in one line, with its exit code and any HTTP status."""

    def __init__(self, message: str, code: int = BAD_INPUT, status: int | None = None) -> None:
        """Keep the message, the exit code and the status the service answered, if any."""
        super().__init__(message)
        self.code, self.status = code, status


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # a redirect would carry the API key to wherever it points
    def redirect_request(self, *_: object, **__: object) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")


def _report(obj: JSONValue) -> None:
    sys.stdout.write(json.dumps(obj, indent=2) + "\n")


def config_path() -> Path:
    """Return where the CLI keeps the service address and the key: the user's own folder."""
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "winnow" / "config.json"


def _server(url: str) -> str:
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        msg = f"the service address must start with http:// or https://, not {url!r}"
        raise CliError(msg)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


def _save_config(server: str, key: str) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    # only this user may read it; on Windows the profile folder already keeps others out
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        json.dump({"server": server, "key": key}, out)
    tmp.replace(path)
    return path


def _config() -> tuple[str, str]:
    path = config_path()
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        msg = "no saved key: run winnow login <service address> first"
        raise CliError(msg) from None
    except (OSError, ValueError) as exc:
        msg = f"cannot read {path}: {exc}"
        raise CliError(msg) from None
    server = obj.get("server") if isinstance(obj, dict) else None
    key = obj.get("key") if isinstance(obj, dict) else None
    if not isinstance(server, str) or not isinstance(key, str) or not key:
        msg = f"{path} is not a saved login: run winnow login again"
        raise CliError(msg)
    return _server(server), key


def _server_of(flag: str | None) -> str:
    if flag:
        return _server(flag)
    return _config()[0]


def _detail(exc: urllib.error.HTTPError) -> str:
    try:
        obj = json.loads(exc.read(MAX_SMALL_BYTES))
    except (OSError, ValueError):
        obj = None
    detail = obj.get("detail") if isinstance(obj, dict) else None
    return detail if isinstance(detail, str) else (exc.reason or "no reason given")


def _call(  # noqa: PLR0913 - one HTTP call: where, how, who and how much to read
    method: str,
    url: str,
    cap: int,
    *,
    key: str | None = None,
    body: dict[str, JSONValue] | None = None,
    expect: int = 200,
) -> bytes:
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)  # noqa: S310 - the scheme is checked by _server
    try:
        with _OPENER.open(request, timeout=TIMEOUT_SECONDS) as reply:
            status: int = reply.status
            raw: bytes = reply.read(cap + 1)
    except urllib.error.HTTPError as exc:
        msg = f"{method} {urllib.parse.urlsplit(url).path}: {exc.code} {_detail(exc)}"
        raise CliError(msg, status=exc.code) from None
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        msg = f"cannot reach {url}: {reason}"
        raise CliError(msg) from None
    if status != expect:
        msg = f"{method} {urllib.parse.urlsplit(url).path}: unexpected status {status}"
        raise CliError(msg)
    if len(raw) > cap:
        msg = f"the reply to {method} {urllib.parse.urlsplit(url).path} is over {cap} bytes"
        raise CliError(msg)
    return raw


def _json(raw: bytes, what: str) -> dict[str, JSONValue]:
    try:
        obj = json.loads(raw)
    except ValueError:
        obj = None
    if not isinstance(obj, dict):
        msg = f"{what} is not a JSON object"
        raise CliError(msg)
    return cast("dict[str, JSONValue]", obj)


def login(args: argparse.Namespace) -> int:
    """Save the service address and the key, read without echo."""
    server = _server(args.server)
    key = getpass.getpass("API key (not shown): ").strip()
    if not key:
        msg = "no key given"
        raise CliError(msg)
    path = _save_config(server, key)
    _say(f"saved the key for {server} in {path}")
    return MATCH


def domains(args: argparse.Namespace) -> int:
    """Print the domains a type B batch can target on this service."""
    server = _server_of(args.server)
    for name in _domains(server):
        _say(name)
    return MATCH


def _domains(server: str) -> list[str]:
    obj = _json(_call("GET", server + "/domains", MAX_SMALL_BYTES), "the domain list")
    names = obj.get("domains")
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        msg = "the service's domain list is not a list of names"
        raise CliError(msg)
    return cast("list[str]", names)


def _write_rows(path: Path, rows: Sequence[Row]) -> None:
    lines = "".join(json.dumps(row_record(r), ensure_ascii=False) + "\n" for r in rows)
    path.write_text(lines, encoding="utf-8")


def _split_exam(rows: Sequence[Row]) -> tuple[list[Row], list[Row]]:
    size = max(1, int(len(rows) * EXAM_SHARE))
    # drawn here and never sent: the service cannot know which rows the exam holds
    chosen = set(secrets.SystemRandom().sample(range(len(rows)), size))
    sent = [r for i, r in enumerate(rows) if i not in chosen]
    exam = [r for i, r in enumerate(rows) if i in chosen]
    return sent, exam


def _prepare(args: argparse.Namespace, folder: Path) -> tuple[list[Row], list[Row], bool]:
    """Load the batch and keep the exam apart; say whether this split was sent before.

    The split reaches the disk just before it is sent and leaves it only when the service
    refuses it, so rows kept there may have reached the service.
    """
    try:
        rows = load_batch(Path(args.lot))
    except (DataError, OSError) as exc:
        raise CliError(str(exc)) from None
    wanted = list(rows) if args.type == "A" else [Row(r.text, None, r.source) for r in rows]
    sent_path, exam_path = folder / "sent.jsonl", folder / "exam.jsonl"
    if not sent_path.is_file():
        if args.type == "A":
            sent, exam = _split_exam(rows)
            return sent, exam, False
        return wanted, [], False
    # the same rows go again, with the same exam kept back, and only if they are this batch
    sent = list(load_batch(sent_path))
    exam = list(load_batch(exam_path)) if exam_path.is_file() else []
    if Counter(sent + exam) != Counter(wanted):
        msg = (
            f"{args.lot} is not the type {args.type} batch {folder} sent before: put that "
            "batch back, or send this one from a new folder with --out"
        )
        raise CliError(msg)
    return sent, exam, True


def _confirm(sent: int, exam: int, *, yes: bool) -> None:
    price = sent / 100_000 * PRICE_PER_100K_ROWS
    _say(NOTICE.format(sent=sent))
    if exam:
        _say(f"Your exam of {exam} rows stays on this machine and is never sent.")
    _say(f"Reference price: ${price:.2f} (nothing is charged with an API key).")
    if yes:
        return
    answer = input("Send it? Type yes to send: ").strip().lower()
    if answer not in {"yes", "y"}:
        msg = "not sent"
        raise CliError(msg, MISMATCH)


def audit(args: argparse.Namespace) -> int:
    """Send a batch, or pick up a job already sent, then wait and check its receipt."""
    server, key = _config()
    folder = Path(args.out) if args.out else Path(args.lot).with_suffix(".winnow")
    job_path = folder / "job.json"
    if args.job:
        return _wait(server, key, folder, _resume(job_path, args.job))
    if job_path.is_file():
        earlier = _json(job_path.read_bytes(), str(job_path))
        # a job that failed may be sent again; any other is still the batch's job
        if "failed" not in earlier:
            sent_as = earlier.get("job")
            msg = f"{folder} was already sent as job {sent_as}: wait for it with --job {sent_as}"
            raise CliError(msg)
    task = cast("TaskType", args.type)
    served: tuple[str, ...] = ()
    if task == "B":
        served = tuple(_domains(server))
        if args.domain not in served:
            msg = f"this service takes these domains: {', '.join(served)}"
            raise CliError(msg)
    domain = args.domain if task == "B" else None
    sent, exam, again = _prepare(args, folder)
    if again:
        _say(f"sending again the rows {folder} sent before, with the same exam kept back")
    try:
        # the service's own domain list decides, not the one this copy of the code ships
        check_client_lot(task, sent, args.size, domain, replace(DEFAULT_SIZES, b_domains=served))
    except RoundError as exc:
        raise CliError(str(exc)) from None
    _confirm(len(sent), len(exam), yes=args.yes)
    body: dict[str, JSONValue] = {
        "task": task,
        "pick_size": args.size,
        "domain": domain,
        "rows": [cast("JSONValue", row_record(r)) for r in sent],
        "accepted": True,
    }
    job_id = _send(server, key, body, folder, None if again else (sent, exam))
    saved = {"job": job_id, "server": server, "task": task, "pick_size": args.size}
    job_path.write_text(json.dumps({**saved, "domain": domain}) + "\n", encoding="utf-8")
    _say(f"sent as job {job_id}; if this stops, wait again with --job {job_id}")
    return _wait(server, key, folder, job_id)


def _send(
    server: str,
    key: str,
    body: dict[str, JSONValue],
    folder: Path,
    split: tuple[list[Row], list[Row]] | None,
) -> str:
    """Send the lot; a split not sent before is kept first, and dropped if the service refuses it.

    Kept before sending, so a lost answer makes the next try send the same rows: no row of the
    exam ever reaches the service.
    """
    if split is not None:
        sent, exam = split
        folder.mkdir(parents=True, exist_ok=True)
        if exam:
            _write_rows(folder / "exam.jsonl", exam)
        _write_rows(folder / "sent.jsonl", sent)
    try:
        return _post(server, key, body)
    except CliError as exc:
        # a 4xx means the service kept nothing; anything else may have reached it
        if split is not None and exc.status in REFUSED:
            for name in ("sent.jsonl", "exam.jsonl"):
                (folder / name).unlink(missing_ok=True)
        raise


def _post(server: str, key: str, body: dict[str, JSONValue]) -> str:
    job = _json(
        _call("POST", server + "/audit", MAX_SMALL_BYTES, key=key, body=body, expect=202), "job"
    )
    job_id = job.get("job")
    if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
        msg = "the service did not return a job id"
        raise CliError(msg)
    return job_id


def _resume(job_path: Path, job_id: str) -> str:
    if not JOB_ID.fullmatch(job_id):
        msg = "a job id is 32 hex characters"
        raise CliError(msg)
    if not job_path.is_file():
        msg = f"{job_path} is missing: pass the batch (or --out) this job was sent from"
        raise CliError(msg)
    if _json(job_path.read_bytes(), str(job_path)).get("job") != job_id:
        msg = f"{job_path} belongs to another job"
        raise CliError(msg)
    return job_id


def _wait(server: str, key: str, folder: Path, job_id: str) -> int:
    seen: tuple[JSONValue, JSONValue] | None = None
    while True:
        job = _json(_call("GET", f"{server}/audit/{job_id}", MAX_JOB_BYTES, key=key), "job")
        state = job.get("state")
        if (state, job.get("round")) != seen:
            seen = (state, job.get("round"))
            if state == "queued":
                _say("waiting for the next round")
            elif state == "running":
                _say(f"in round {job.get('round')}; a round takes about half an hour")
        if state == "done":
            return _finish(folder, job)
        if state == "failed":
            job_path = folder / "job.json"
            saved = _json(job_path.read_bytes(), str(job_path))
            saved["failed"] = job.get("reason")
            job_path.write_text(json.dumps(saved) + "\n", encoding="utf-8")
            msg = f"job {job_id} failed: {job.get('reason')}; send the batch again"
            raise CliError(msg, MISMATCH)
        time.sleep(POLL_SECONDS)


def _finish(folder: Path, job: dict[str, JSONValue]) -> int:
    result = job.get("result")
    if not isinstance(result, dict):
        msg = "the finished job has no result"
        raise CliError(msg)
    receipt, round_file, file = (result.get(k) for k in ("receipt", "round_file", "published"))
    if not isinstance(file, dict):
        msg = "the finished job has no published round file"
        raise CliError(msg)
    file_path = folder / "published.json"
    file_path.write_text(json.dumps(file) + "\n", encoding="utf-8")
    if not isinstance(receipt, dict) or not isinstance(round_file, dict):
        msg = f"round {job.get('round')} gave no receipt: {result.get('note')}"
        raise CliError(msg, MISMATCH)
    (folder / "receipt.json").write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    (folder / "round.json").write_text(json.dumps(round_file) + "\n", encoding="utf-8")
    differences = check_receipt(round_file, receipt)
    sent = load_batch(folder / "sent.jsonl")
    if file.get("index") != job.get("round") or file.get("client") is not True:
        differences.append("published.json is not the client round of this job")
    else:
        differences += client_differences(file, receipt, round_file, sent)
    coreset = _coreset(receipt)
    _write_rows(folder / "coreset.jsonl", coreset)
    chain_path = folder / "chain.json"
    report: dict[str, JSONValue] = {
        "job": job.get("job"),
        "round": job.get("round"),
        "hotkey": receipt.get("hotkey"),
        "score": receipt.get("score"),
        "hygiene": receipt.get("hygiene"),
        "exam_removed": receipt.get("exam_removed"),
        "source_values": receipt.get("source_values"),
        "coreset_rows": len(coreset),
        "match": not differences,
        "differences": cast("JSONValue", differences),
        "saved_in": str(folder),
        # the chain is read with the subnet's SDK, which this command does not install
        "chain_check": [
            (
                "uv run --locked --extra subnet python -m winnow.subnet.recompute "
                f"{file_path} --network NETWORK -o {chain_path}"
            ),
            f"uv run python scripts/judge.py subnet {file_path} --chain {chain_path}",
        ],
    }
    score_obj = receipt.get("score")
    if not coreset:
        why = score_obj.get("reason") if isinstance(score_obj, dict) else None
        report["no_coreset"] = why or "no row of the pick is a row of your batch"
    exam_path = folder / "exam.jsonl"
    if coreset and exam_path.is_file():
        report["your_exam"] = measure_local(sent, coreset, load_batch(exam_path))
    _report(report)
    return MATCH if coreset and not differences else MISMATCH


def _coreset(receipt: dict[str, JSONValue]) -> list[Row]:
    items = receipt.get("coreset")
    if not isinstance(items, list):
        msg = "the receipt has no 'coreset' list"
        raise CliError(msg)
    rows: list[Row] = []
    for n, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            msg = f"coreset row {n} must be an object"
            raise CliError(msg)
        rows.append(make_row(dict(item), n))
    return rows


def verify(args: argparse.Namespace) -> int:
    """Recompute a receipt from its round file, or the subnet's published rounds."""
    if args.round is None and not args.all:
        if not (args.round_file and args.receipt):
            msg = "give a round file and a receipt, or --round N, or --all"
            raise CliError(msg)
        differences = check_receipt(read_json(Path(args.round_file)), read_json(Path(args.receipt)))
        _report({"match": not differences, "differences": cast("JSONValue", differences)})
        return MISMATCH if differences else MATCH
    server = _server_of(args.server)
    text = _call("GET", server + "/rounds/registry", MAX_REGISTRY_BYTES).decode("utf-8")
    registry = registry_lines(text)
    client = {line.get("index") for line in registry if line.get("client") is True}
    if args.all:
        listed = _json(_call("GET", server + "/rounds", MAX_SMALL_BYTES), "the round list")
        numbers = listed.get("rounds")
        if not isinstance(numbers, list) or not all(isinstance(n, int) for n in numbers):
            msg = "the service's round list is not a list of numbers"
            raise CliError(msg)
        wanted = cast("list[int]", numbers)
    else:
        wanted = [args.round]
    reports: list[JSONValue] = []
    for index in wanted:
        if index in client:
            reports.append({"round": index, "skipped": "a client round is not public"})
            continue
        raw = _call("GET", f"{server}/rounds/{index}", MAX_ROUND_BYTES)
        report = subnet_report(_json(raw, f"round {index}"), None, registry)
        reports.append({"round": index, **report})
    _report(
        {
            "server": server,
            "checked": "each number against the published file and the registry; "
            "not against the chain, which recompute checks with the subnet extra",
            "rounds": reports,
        }
    )
    matched = all(not isinstance(r, dict) or r.get("match", True) for r in reports)
    return MATCH if matched else MISMATCH


def parser() -> argparse.ArgumentParser:
    """Build the command line."""
    top = argparse.ArgumentParser(
        prog="winnow", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = top.add_subparsers(dest="command", required=True)
    log_in = sub.add_parser("login", help="save the service address and your API key")
    log_in.add_argument("server", help="the service address, such as http://your-server:8090")
    send = sub.add_parser("audit", help="send a batch and check its receipt")
    send.add_argument("lot", help="your batch: .jsonl or .csv, with text and label columns")
    send.add_argument("--type", choices=("A", "B"), default="A", help="A with labels, B without")
    send.add_argument("--size", type=int, required=True, help="how many rows you want back")
    send.add_argument("--domain", help="type B: the domain to target (winnow domains)")
    send.add_argument("--yes", action="store_true", help="accept the notice without asking")
    send.add_argument("--out", help="where to keep the exam and the results")
    send.add_argument("--job", help="wait again for a job this batch was sent as")
    check = sub.add_parser("verify", help="recompute a receipt or the published rounds")
    check.add_argument("round_file", nargs="?", help="a round file")
    check.add_argument("receipt", nargs="?", help="the receipt to recompute from it")
    which = check.add_mutually_exclusive_group()
    which.add_argument("--round", type=int, help="a round the subnet published")
    which.add_argument("--all", action="store_true", help="every published round")
    check.add_argument("--server", help="the service address; the saved one if left out")
    listing = sub.add_parser("domains", help="list the domains a type B batch can target")
    listing.add_argument("--server", help="the service address; the saved one if left out")
    return top


def main(argv: Sequence[str] | None = None) -> int:
    """Run winnow; exit 0 on a match, 1 on a mismatch or a refusal, 2 on unusable input."""
    args = parser().parse_args(argv)
    commands = {"login": login, "audit": audit, "verify": verify, "domains": domains}
    try:
        return commands[args.command](args)
    except CliError as exc:
        sys.stderr.write(f"winnow: {exc}\n")
        return exc.code
    except (ReceiptError, DataError, OSError, ValueError) as exc:
        sys.stderr.write(f"winnow: {exc}\n")
        return BAD_INPUT


def run() -> NoReturn:
    """Entry point of the winnow command."""
    sys.exit(main())


if __name__ == "__main__":
    run()
