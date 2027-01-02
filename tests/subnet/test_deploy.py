from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

pytest.importorskip("bittensor")

from fastapi import FastAPI
from fastapi.routing import APIRoute

from winnow.subnet.api import MAX_LOT_BYTES, add_client_routes, api_key_payer
from winnow.subnet.api_keys import KeyBook
from winnow.subnet.jobs import JobStore
from winnow.subnet.miner import MAX_BODY_BYTES, OTHER_BODY_BYTES, add_routes
from winnow.subnet.settings import PROFILES
from winnow.subnet.validator import RoundStore, rounds_app

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from winnow.subnet.miner import Work

ROOT = Path(__file__).resolve().parents[2]
CONF = (ROOT / "deploy/nginx/winnow.conf").read_text(encoding="utf-8")
UNITS = ROOT / "deploy/systemd"
SIZES = {"k": 1024, "m": 1024 * 1024}
# the offset install-server.sh asks for in .env
OFFSET = 10000
JOB = "f" * 32


def _size(value: str) -> int:
    return int(value[:-1]) * SIZES[value[-1]]


class Location:
    """One nginx location: how it matches, the one method it lets through and its body cap."""

    def __init__(self, kind: str, where: str, body: str, default_cap: int) -> None:
        """Read the location's own directives, falling back to its server's body cap."""
        self.kind, self.where = kind, where
        method = re.search(r"limit_except (\w+) \{ deny all; \}", body)
        self.method = method.group(1) if method else None
        cap = re.search(r"client_max_body_size (\w+);", body)
        self.cap = _size(cap.group(1)) if cap else default_cap
        self.forwards = "proxy_pass" in body

    def matches(self, path: str) -> bool:
        """Whether nginx would pick this location for `path` (no prefix locations but /)."""
        if self.kind == "=":
            return path == self.where
        if self.kind == "~":
            return re.search(self.where, path) is not None
        return path.startswith(self.where)


def _server(port: int) -> list[Location]:
    blocks = CONF.split("\nserver {")[1:]
    block = next(b for b in blocks if re.search(rf"^    listen {port};$", b, re.MULTILINE))
    default = re.search(r"^    client_max_body_size (\w+);", block, re.MULTILINE)
    assert default is not None
    return [
        Location(kind or "", where, body, _size(default.group(1)))
        for kind, where, body in re.findall(
            r"^    location (?:(=|~) )?(\S+) \{(.*?)^    \}", block, re.MULTILINE | re.DOTALL
        )
    ]


def _pick(locations: list[Location], path: str) -> Location:
    """Pick as nginx does: an exact match, then the first regex, then the / prefix."""
    for kind in ("=", "~", ""):
        for location in locations:
            if location.kind == kind and location.matches(path):
                return location
    msg = f"no location for {path}"
    raise AssertionError(msg)


def _routes(app: FastAPI) -> set[tuple[str, str]]:
    return {
        (method, route.path.replace("{index}", "7").replace("{job_id}", JOB))
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods or ()
    }


def _miner_routes() -> set[tuple[str, str]]:
    async def auth() -> object:
        return SimpleNamespace(hotkey_ss58=None)

    app = FastAPI()
    add_routes(app, auth, cast("Work", SimpleNamespace()), lambda: None)
    # the starter's BaseMiner adds /health next to Winnow's routes
    return _routes(app) | {("GET", "/health")}


def _coordinator_routes(tmp_path: Path) -> set[tuple[str, str]]:
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield

    # the app the coordinator serves: its rounds and the client API
    payer = api_key_payer(KeyBook(tmp_path / "keys.json"))
    jobs = JobStore(tmp_path / "jobs")
    app = rounds_app(
        RoundStore(tmp_path), lifespan, extra=lambda a: add_client_routes(a, jobs, payer, {})
    )
    return _routes(app)


def _check(locations: list[Location], routes: set[tuple[str, str]]) -> None:
    for method, path in routes:
        location = _pick(locations, path)
        assert location.forwards, f"{method} {path} is not forwarded"
        assert location.method == method, f"{path} lets {location.method} through, not {method}"
    served = {_pick(locations, path).where for _, path in routes}
    stale = {location.where for location in locations if location.forwards} - served
    assert not stale, f"locations that forward to no route: {stale}"


def test_the_proxy_forwards_exactly_the_miner_routes_with_their_methods() -> None:
    routes = _miner_routes()
    assert routes == {
        ("GET", "/health"),
        ("GET", "/roles"),
        ("POST", "/curate"),
        ("POST", "/poison"),
    }
    for port in range(8091, 8096):
        _check(_server(port), routes)


def test_the_proxy_forwards_exactly_the_coordinator_routes(tmp_path: Path) -> None:
    routes = _coordinator_routes(tmp_path)
    assert {("GET", "/rounds/7"), ("POST", "/audit"), ("GET", f"/audit/{JOB}")} <= routes
    _check(_server(8090), routes)


def test_the_proxy_takes_a_lot_as_large_as_the_api_reads_and_no_larger() -> None:
    audit = _pick(_server(8090), "/audit")
    assert audit.cap == MAX_LOT_BYTES
    assert "zone=winnow_audit burst=2" in CONF
    assert not _pick(_server(8090), "/audit/x").forwards


@pytest.mark.parametrize("path", ["/docs", "/openapi.json", "/redoc", "/curate/", "/rounds/x"])
def test_any_other_path_gets_404_from_the_proxy(path: str) -> None:
    for port in (8090, 8091):
        assert not _pick(_server(port), path).forwards


def test_the_proxy_caps_each_body_at_the_miner_own_cap() -> None:
    locations = _server(8091)
    for path, cap in MAX_BODY_BYTES.items():
        assert _pick(locations, path).cap == cap
    assert _pick(locations, "/roles").cap == OTHER_BODY_BYTES
    assert _pick(_server(8090), "/rounds").cap == OTHER_BODY_BYTES


def test_each_public_port_goes_to_its_neuron_plus_the_offset() -> None:
    for port in range(8091, 8096):
        assert f"    {port} 127.0.0.1:{port + OFFSET};" in CONF
    assert CONF.count(f"proxy_pass http://127.0.0.1:{8090 + OFFSET};") == 6


def _map(variable: str) -> dict[str, str]:
    block = re.search(rf"^map \S+ \{variable} \{{\n(.*?)\n\}}", CONF, re.MULTILINE | re.DOTALL)
    assert block is not None, variable
    return dict(line.strip().rstrip(";").split(None, 1) for line in block.group(1).splitlines())


def test_no_cap_is_shared_between_addresses() -> None:
    zones = re.findall(r"^limit_(?:conn|req)_zone (\S+) zone=", CONF, re.MULTILINE)
    assert zones
    for key in zones:
        assert _map(key)["0"].startswith("$binary_remote_addr"), key
    used = set(re.findall(r"limit_conn (\w+) \d+;", CONF))
    assert used == {"winnow_conn_ip"}


def test_the_servers_own_addresses_skip_every_cap() -> None:
    # the coordinator calls the miners from the server itself; an empty key is never counted
    assert re.search(r"^map \$remote_addr \$winnow_self \{", CONF, re.MULTILINE)
    assert _map("$winnow_self") == {"default": "0", "include": "/etc/nginx/winnow-self.map"}
    for key in set(re.findall(r"^limit_(?:conn|req)_zone (\S+) zone=", CONF, re.MULTILINE)):
        assert re.search(rf"^map \$winnow_self \{key} \{{", CONF, re.MULTILINE), key
        assert _map(key)["default"] == '""', key


def test_every_server_refuses_a_body_on_get_before_reading_it() -> None:
    blocks = CONF.split("\nserver {")[1:]
    assert len(blocks) == 2
    for block in blocks:
        assert "if ($winnow_get_body) {\n        return 413;" in block
    rules = re.search(r"\$winnow_get_body \{(.*?)\n\}", CONF, re.DOTALL)
    assert rules is not None
    patterns = re.findall(r'"~(.+?)" (\d);', rules.group(1))

    def refused(key: str) -> bool:
        return next((v == "1" for p, v in patterns if re.search(p, key)), False)

    assert [refused(k) for k in ("GET::", "GET:0:", "HEAD::", "POST:4194304:")] == [False] * 4
    assert [refused(k) for k in ("GET:5:", "GET::chunked", "HEAD:1:")] == [True] * 3


def test_round_files_are_sent_at_a_capped_rate() -> None:
    for path in ("/rounds", "/rounds/7", "/rounds/registry"):
        location = _pick(_server(8090), path)
        assert location.forwards
        assert "limit_rate 1m;" in _location_text(8090, location.where)


def _location_text(port: int, where: str) -> str:
    blocks = CONF.split("\nserver {")[1:]
    block = next(b for b in blocks if re.search(rf"^    listen {port};$", b, re.MULTILINE))
    start = block.index(f" {where} {{")
    return block[start : block.index("\n    }", start)]


NEURONS = ("winnow-coordinator.service", "winnow-independent.service", "winnow-miner@.service")


def test_a_neuron_service_never_stops_retrying_every_30_seconds() -> None:
    for name in NEURONS:
        lines = (UNITS / name).read_text(encoding="utf-8").splitlines()
        for line in ("StartLimitIntervalSec=0", "Restart=on-failure", "RestartSec=30"):
            assert line in lines, (name, line)
        assert not [
            x for x in lines if x.startswith(("StartLimitBurst", "RestartSteps", "RestartMax"))
        ]


def test_one_address_is_capped_at_32_connections_before_nginx() -> None:
    rules = (ROOT / "deploy/nftables/winnow.nft").read_text(encoding="utf-8")
    # the file replaces only its own table, so loading it twice leaves one copy and no other rule
    assert rules.index("table ip winnow {}") < rules.index("delete table ip winnow")
    assert "flush ruleset" not in rules
    assert rules.index('include "/etc/winnow/self.nft"') < rules.index("$WINNOW_SELF")
    assert re.search(
        r"tcp dport 8090-8095 ip saddr != \$WINNOW_SELF ct state new "
        r"add @per_address \{ ip saddr ct count over 32 \} reject",
        rules,
    )
    unit = (UNITS / "winnow-firewall.service").read_text(encoding="utf-8")
    assert "Before=nginx.service" in unit
    assert "ExecStart=/usr/sbin/nft -f /etc/winnow/winnow.nft" in unit


def test_the_services_run_every_profile_through_run_sh() -> None:
    target = (UNITS / "winnow.target").read_text(encoding="utf-8")
    assert set(re.findall(r"winnow-miner@(\w+)\.service", target)) == set(PROFILES)
    assert "winnow-coordinator.service" in target
    roles = {
        name: re.search(
            r"^ExecStart=@REPO@/scripts/run\.sh \.env (.+)$",
            (UNITS / name).read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        for name in NEURONS
    }
    assert {name: m.group(1) if m else None for name, m in roles.items()} == {
        "winnow-coordinator.service": "coordinator",
        "winnow-independent.service": "independent",
        "winnow-miner@.service": "miner %i",
    }
