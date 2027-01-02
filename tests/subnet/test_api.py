from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from conftest import ROUND_SECRET, SEED_PULSE

from winnow.data import Row
from winnow.rounds import (
    CLIENT_MIN_ROWS,
    DEFAULT_SIZES,
    MAX_POSITIONS,
    Pool,
    draw_client_a,
    draw_client_b,
    open_round,
    view,
)
from winnow.subnet.api_keys import KeyBook
from winnow.subnet.jobs import JobStore
from winnow.subnet.protocol import (
    MAX_CURATE_BYTES,
    curate_bytes_bound,
    curate_task,
    spec_bytes_bound,
)
from winnow.subnet.validator import encode

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fastapi.testclient import TestClient

    from winnow.canonical import JSONValue
    from winnow.rounds import Draft

pytest.importorskip("fastapi")

DOMAINS = {"r/AITAH": 40_000, "r/politics": 50_000}
MOST = 2**64 - 1


def lot_rows(n: int = CLIENT_MIN_ROWS, words: int = 6, first: str = "a") -> list[Row]:
    return [
        Row(
            f"{first} {'billing' if i % 2 else 'repair'} row {i} " + "word " * words,
            ("billing", "repair")[i % 2],
            "feed-1",
        )
        for i in range(n)
    ]


def lot(lines: list[Row], **change: JSONValue) -> dict[str, JSONValue]:
    body: dict[str, JSONValue] = {
        "task": "A",
        "pick_size": 300,
        "domain": None,
        "rows": [{"text": r.text, "label": r.label, "source": r.source} for r in lines],
        "accepted": True,
    }
    body.update(change)
    return body


@pytest.fixture
def keys(tmp_path: Path) -> KeyBook:
    return KeyBook(tmp_path / "keys.json")


@pytest.fixture
def http(tmp_path: Path, keys: KeyBook) -> Iterator[TestClient]:
    from fastapi import FastAPI  # noqa: PLC0415 - installed with the subnet extra
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from winnow.subnet.api import add_client_routes, api_key_payer  # noqa: PLC0415

    app = FastAPI()
    add_client_routes(app, JobStore(tmp_path / "jobs"), api_key_payer(keys), DOMAINS)
    with TestClient(app) as client:
        yield client


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def test_the_domains_are_the_ones_the_pool_has_examples_of(http: TestClient) -> None:
    assert http.get("/domains").json() == {"domains": ["r/AITAH", "r/politics"]}


def test_no_key_a_wrong_key_and_a_revoked_key_get_401(http: TestClient, keys: KeyBook) -> None:
    body = lot(lot_rows())
    missing = http.post("/audit", json=body)
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"
    assert http.post("/audit", json=body, headers=bearer("wnw_wrong")).status_code == 401
    assert http.post("/audit", json=body, headers={"Authorization": "Basic x"}).status_code == 401
    key = keys.new("ana")
    keys.revoke("ana")
    assert http.post("/audit", json=body, headers=bearer(key)).status_code == 401
    assert http.get("/audit/" + "0" * 32).status_code == 401


def test_a_lot_is_queued_and_only_the_key_that_sent_it_follows_it(
    http: TestClient, keys: KeyBook
) -> None:
    ana, bob = keys.new("ana"), keys.new("bob")
    sent = http.post("/audit", json=lot(lot_rows()), headers=bearer(ana))
    assert sent.status_code == 202
    assert sent.headers["cache-control"] == "no-store"
    job = sent.json()
    assert (job["state"], job["task"], job["rows"], job["round"]) == ("queued", "A", 1000, None)
    assert "result" not in job
    mine = http.get(f"/audit/{job['job']}", headers=bearer(ana))
    assert mine.status_code == 200
    assert mine.json() == job
    assert mine.headers["cache-control"] == "no-store"
    # another key's job and no job answer the same
    assert http.get(f"/audit/{job['job']}", headers=bearer(bob)).status_code == 404
    assert http.get("/audit/" + "f" * 32, headers=bearer(ana)).status_code == 404
    assert http.get("/audit/..%2F..%2Fkeys", headers=bearer(ana)).status_code == 404


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"owner": "bob"}, 422),
        ({"accepted": False}, 422),
        ({"accepted": "yes"}, 422),
        ({"task": "C"}, 422),
        ({"pick_size": "300"}, 422),
        ({"pick_size": True}, 422),
        ({"pick_size": 0}, 422),
        ({"domain": 5}, 422),
        ({"task": "B", "domain": "r/unknown"}, 422),
        ({"task": "B", "domain": "r/AmItheAsshole"}, 422),
        ({"rows": {"text": "x"}}, 422),
    ],
)
def test_a_lot_of_the_wrong_shape_is_refused(
    http: TestClient, keys: KeyBook, change: dict[str, JSONValue], status: int
) -> None:
    key = keys.new("ana")
    body = lot(lot_rows(), **change)
    assert http.post("/audit", json=body, headers=bearer(key)).status_code == status


@pytest.mark.parametrize(
    "bad",
    [{"text": "x", "owner": "bob"}, {"label": "a"}, {"text": "   "}, {"text": 5}, "text"],
)
def test_one_bad_row_among_a_thousand_good_ones_refuses_the_lot(
    http: TestClient, keys: KeyBook, bad: JSONValue
) -> None:
    key = keys.new("ana")
    body = lot(lot_rows())
    rows = body["rows"]
    assert isinstance(rows, list)
    rows.append(bad)
    answer = http.post("/audit", json=body, headers=bearer(key))
    assert answer.status_code == 422
    assert "1001" in answer.json()["detail"]


def test_a_missing_field_a_non_json_body_and_too_many_rows_are_refused(
    http: TestClient, keys: KeyBook
) -> None:
    key = keys.new("ana")
    body = lot(lot_rows())
    del body["accepted"]
    assert http.post("/audit", json=body, headers=bearer(key)).status_code == 422
    assert http.post("/audit", content=b"{nope", headers=bearer(key)).status_code == 400
    many = lot([Row("x")] * (MAX_POSITIONS + 1))
    answer = http.post("/audit", json=many, headers=bearer(key))
    assert answer.status_code == 422
    assert str(MAX_POSITIONS) in answer.json()["detail"]


def test_a_body_over_the_read_cap_gets_413(http: TestClient, keys: KeyBook) -> None:
    from winnow.subnet.api import MAX_LOT_BYTES  # noqa: PLC0415

    key = keys.new("ana")
    big = b'{"rows":["' + b"x" * MAX_LOT_BYTES + b'"]}'
    assert http.post("/audit", content=big, headers=bearer(key)).status_code == 413


def test_a_key_holds_three_lots_at_once_and_the_fourth_gets_429(
    http: TestClient, keys: KeyBook
) -> None:
    key = keys.new("ana")
    body = lot(lot_rows())
    for _ in range(3):
        assert http.post("/audit", json=body, headers=bearer(key)).status_code == 202
    assert http.post("/audit", json=body, headers=bearer(key)).status_code == 429
    assert http.post("/audit", json=body, headers=bearer(keys.new("bob"))).status_code == 202


def largest_fitting(first: str) -> tuple[list[Row], list[Row]]:
    """Return the largest lot of this shape whose task bound fits, and one word more."""
    words = 0
    assert curate_bytes_bound("A", lot_rows(words=0, first=first), None, 0) <= MAX_CURATE_BYTES
    while curate_bytes_bound("A", lot_rows(words=words + 50, first=first), None, 0) <= (
        MAX_CURATE_BYTES
    ):
        words += 50
    while curate_bytes_bound("A", lot_rows(words=words + 1, first=first), None, 0) <= (
        MAX_CURATE_BYTES
    ):
        words += 1
    return lot_rows(words=words, first=first), lot_rows(words=words + 1, first=first)


def real_task_bytes(draft: Draft) -> int:
    sealed = open_round(draft, ROUND_SECRET, SEED_PULSE)
    return len(encode(curate_task(sealed, view(sealed, "hk-a"), MOST).record()))


@pytest.mark.parametrize("first", ["a", "\u00e9" * 40, "w" * 1_500])
def test_the_largest_lot_the_api_takes_fits_a_curators_task(
    http: TestClient, keys: KeyBook, first: str
) -> None:
    fits, over = largest_fitting(first)
    bound = curate_bytes_bound("A", fits, None, 0)
    draft = draw_client_a(0, ROUND_SECRET, fits, 300)
    assert real_task_bytes(draft) <= bound <= MAX_CURATE_BYTES
    key = keys.new("ana")
    assert http.post("/audit", json=lot(fits), headers=bearer(key)).status_code == 202
    refused = http.post("/audit", json=lot(over), headers=bearer(key))
    assert refused.status_code == 413
    assert "too large for a curator" in refused.json()["detail"]


def test_a_type_b_task_fits_the_bound_with_the_pools_examples() -> None:
    texts = [f"c0 example {i} " + "long " * (i % 300) for i in range(400)]
    pool = Pool.build([Row(t, "c0", "2025-07") for t in texts])
    sizes = replace(DEFAULT_SIZES, b_domains=("c0",), b_spec=100, b_reserve=200, b_exam=100)
    rows = [Row(r.text, None, r.source) for r in lot_rows(words=400, first="z" * 500)]
    draft = draw_client_b(pool, 0, ROUND_SECRET, rows, pick_size=300, domain="c0", sizes=sizes)
    spec = spec_bytes_bound(texts, sizes.b_spec)
    assert real_task_bytes(draft) <= curate_bytes_bound("B", rows, "c0", spec)
    assert spec == sum(sorted((len(json.dumps(t)) + 1 for t in texts), reverse=True)[:100])
