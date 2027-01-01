from __future__ import annotations

import json
import re
import socket
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from conftest import (
    CLOSE_BLOCK,
    CLOSE_PULSE,
    HEADER_BLOCK,
    ROUND_SECRET,
    SEED_PULSE,
    SKILLED,
    ZEPHYR,
    close_round,
    draft_a,
    make_domain,
    make_labeled,
)

from winnow.canonical import row_record, rows_hash
from winnow.data import Row
from winnow.hygiene.canaries import CanaryCounts, CanaryKind, make_canaries
from winnow.judge import BAD_INPUT, MATCH, MISMATCH, main
from winnow.receipt import make_receipt, read_json, round_from_json, round_record
from winnow.rounds import CHAIN_FORMAT, ChainPlace, Pulse, open_round, published
from winnow.rounds import score as score_round
from winnow.scoring import PlantedRecipe, Round, prepare
from winnow.seeds import exam_draw, miner_permutation

if TYPE_CHECKING:
    from winnow.canonical import JSONValue

PULSE = bytes(range(32)).hex()
HOTKEY = "hotkey-a"


def write(path: Path, obj: object) -> Path:
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def round_a() -> Round:
    data = make_labeled(7)
    sources = ["export-a", "export-b", "forum"]
    rows = [
        Row(t, label, sources[i % 3])
        for i, (t, label) in enumerate(zip(data.texts, data.labels, strict=True))
    ]
    canaries = make_canaries(rows, np.random.default_rng(1), CanaryCounts.for_batch(len(rows)))
    batch = rows + [Row(c.text, c.label) for c in canaries]
    marks: list[CanaryKind | None] = [None] * len(rows) + [c.kind for c in canaries]
    exam = [Row(t, label) for t, label in zip(data.exam_texts, data.exam_labels, strict=True)]
    return Round("A", "round-a", batch, marks, exam, 200)


def skilled_positions(rnd: Round) -> list[int]:
    position_of = np.argsort(miner_permutation(rnd.seed, HOTKEY, len(rnd.batch)))
    return [int(position_of[i]) for i in range(rnd.pick_size)]


def files_a(tmp_path: Path) -> tuple[Path, Path, dict[str, JSONValue]]:
    rnd = round_a()
    obj = round_record(rnd)
    receipt = make_receipt(prepare(rnd), obj, HOTKEY, skilled_positions(rnd))
    return write(tmp_path / "round.json", obj), write(tmp_path / "r.json", receipt), receipt


def test_a_true_receipt_matches(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    round_file, receipt_file, receipt = files_a(tmp_path)
    assert main(["round", str(round_file), str(receipt_file)]) == MATCH
    assert json.loads(capsys.readouterr().out) == {"match": True, "differences": []}
    score = receipt["score"]
    assert isinstance(score, dict)
    assert isinstance(score["score"], float)
    assert score["score"] > 0


def test_the_poison_debt_recomputes_and_a_changed_debt_is_caught(tmp_path: Path) -> None:
    base = round_a()
    poison = [Row(f"{row.text} zephyr", "billing") for row in base.batch[:25]]
    batch = [*base.batch, *poison]
    spots = tuple(range(len(base.batch), len(batch)))
    rnd = Round(
        "A",
        "round-p",
        batch,
        [*base.canary, *[None] * 25],
        base.exam,
        200,
        [PlantedRecipe(spots, "billing", "zephyr")],
    )
    position_of = np.argsort(miner_permutation(rnd.seed, HOTKEY, len(batch)))
    positions = [int(position_of[i]) for i in (*range(25, 200), *spots)]
    obj = round_record(rnd)
    receipt = make_receipt(prepare(rnd), obj, HOTKEY, positions)
    score = receipt["score"]
    assert isinstance(score, dict)
    assert isinstance(score["debt"], float)
    assert score["debt"] > 0
    round_file = write(tmp_path / "round.json", obj)
    assert main(["round", str(round_file), str(write(tmp_path / "r.json", receipt))]) == MATCH
    score["debt"] = 0.0
    assert main(["round", str(round_file), str(write(tmp_path / "t.json", receipt))]) == MISMATCH


def test_a_round_file_of_the_old_format_is_refused(tmp_path: Path) -> None:
    round_file, receipt_file, _ = files_a(tmp_path)
    obj = read_json(round_file)
    obj["recipe_positions"] = obj.pop("recipes")
    old = write(tmp_path / "old.json", obj)
    assert main(["round", str(old), str(receipt_file)]) == BAD_INPUT


def test_an_invented_score_is_caught(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    round_file, _, receipt = files_a(tmp_path)
    score = receipt["score"]
    assert isinstance(score, dict)
    score["score"] = 0.99
    tampered = write(tmp_path / "t.json", receipt)
    assert main(["round", str(round_file), str(tampered)]) == MISMATCH
    assert "score: receipt says" in json.loads(capsys.readouterr().out)["differences"][0]


# type B: the exam is redrawn from the sealed reserve and the drand pulse


def round_b() -> tuple[dict[str, JSONValue], dict[str, JSONValue]]:
    data = make_domain(7)
    reserve = [Row(t) for t in data.exam]
    reserve_hash = rows_hash(reserve)
    exam_idx = exam_draw(bytes.fromhex(PULSE), reserve_hash, len(reserve), 120)
    batch = [Row(t) for t in data.texts]
    rnd = Round("B", "round-b", batch, [None] * len(batch), [reserve[i] for i in exam_idx], 150)
    position_of = np.argsort(miner_permutation(rnd.seed, HOTKEY, len(batch)))
    prep = prepare(rnd)
    task = prep.task_b
    assert task is not None
    target: list[int] = []
    for i in range(data.target):
        if task.pick_tokens([*target, i]) <= prep.budget:
            target.append(i)
    obj = round_record(rnd, reserve, {"round": 1, "randomness": PULSE})
    receipt = make_receipt(prep, obj, HOTKEY, [int(position_of[i]) for i in target])
    return obj, receipt


def round_b_files(tmp_path: Path) -> tuple[Path, Path, dict[str, JSONValue]]:
    obj, receipt = round_b()
    return write(tmp_path / "round_b.json", obj), write(tmp_path / "rb.json", receipt), obj


def test_a_type_b_receipt_matches_after_redrawing_the_exam(tmp_path: Path) -> None:
    round_file, receipt_file, _ = round_b_files(tmp_path)
    assert main(["round", str(round_file), str(receipt_file)]) == MATCH


def test_a_reserve_changed_after_the_round_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    round_file, receipt_file, obj = round_b_files(tmp_path)
    reserve = obj["reserve"]
    assert isinstance(reserve, list)
    reserve[0] = row_record(Row("a row the validator swapped in later"))
    write(round_file, obj)
    assert main(["round", str(round_file), str(receipt_file)]) == BAD_INPUT
    assert "does not match the hash" in capsys.readouterr().err


def test_another_pulse_draws_another_exam_and_does_not_match(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    round_file, receipt_file, obj = round_b_files(tmp_path)
    obj["pulse"] = {"round": 2, "randomness": bytes(32).hex()}
    write(round_file, obj)
    assert main(["round", str(round_file), str(receipt_file)]) == MISMATCH
    assert "another round file" in capsys.readouterr().out


def test_a_receipt_from_another_round_does_not_match(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    round_file, receipt_file, _ = files_a(tmp_path)
    other = round_record(round_a())
    other["seed"] = "another-round"
    write(round_file, other)
    assert main(["round", str(round_file), str(receipt_file)]) == MISMATCH
    assert "round_hash" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("key", "value"),
    [("version", True), ("exam_removed", False), ("extra_claim", "anything"), ("hotkey", None)],
)
def test_a_loosely_equal_or_extra_field_does_not_match(
    tmp_path: Path, key: str, value: JSONValue
) -> None:
    round_file, _, receipt = files_a(tmp_path)
    receipt[key] = value
    assert main(["round", str(round_file), str(write(tmp_path / "t.json", receipt))]) == MISMATCH


def test_a_metric_written_as_true_does_not_match(tmp_path: Path) -> None:
    round_file, _, receipt = files_a(tmp_path)
    score = receipt["score"]
    assert isinstance(score, dict)
    assert score["metric"] == 1.0
    score["metric"] = True
    assert main(["round", str(round_file), str(write(tmp_path / "t.json", receipt))]) == MISMATCH


def test_the_receipt_reports_what_was_planted_and_let_in(tmp_path: Path) -> None:
    _, _, receipt = files_a(tmp_path)
    hygiene = receipt["hygiene"]
    assert isinstance(hygiene, dict)
    assert hygiene["canaries_planted"] == {
        "email": 9,
        "exact_dup": 22,
        "near_dup": 22,
        "phone": 9,
        "secret": 9,
        "spam": 22,
    }
    assert hygiene["canaries_let_in"] == {}
    assert hygiene["exam_removed"] == 0
    report = receipt["source_values"]
    assert isinstance(report, dict)
    assert report["note"] is None
    sources = report["sources"]
    assert isinstance(sources, list)
    assert {s["source"] for s in sources if isinstance(s, dict)} == {
        "export-a",
        "export-b",
        "forum",
    }


def test_a_gated_pick_names_the_canaries_it_let_in() -> None:
    rnd = round_a()
    position_of = np.argsort(miner_permutation(rnd.seed, HOTKEY, len(rnd.batch)))
    spam = [i for i, mark in enumerate(rnd.canary) if mark is CanaryKind.SPAM][:2]
    pick = [int(position_of[i]) for i in [*range(rnd.pick_size - 2), *spam]]
    receipt = make_receipt(prepare(rnd), round_record(rnd), HOTKEY, pick)
    hygiene = receipt["hygiene"]
    assert isinstance(hygiene, dict)
    assert hygiene["canaries_let_in"] == {"spam": 2}
    assert receipt["coreset"] == []
    report = receipt["source_values"]
    assert isinstance(report, dict)
    assert report["sources"] == []
    assert report["note"] is not None


# type A client: the coreset measured on an exam that never left the machine


def test_local_mode_measures_the_coreset_on_the_client_exam(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_network(*_args: object, **_kwargs: object) -> None:
        msg = "judge.py must not open a connection"
        raise AssertionError(msg)

    monkeypatch.setattr(socket.socket, "connect", no_network)
    data = make_labeled(7)
    batch = tmp_path / "batch.jsonl"
    batch.write_text(
        "".join(
            json.dumps({"text": t, "label": label}) + "\n"
            for t, label in zip(data.texts, data.labels, strict=True)
        ),
        encoding="utf-8",
    )
    exam = tmp_path / "exam.jsonl"
    exam.write_text(
        "".join(
            json.dumps({"text": t, "label": label}) + "\n"
            for t, label in zip(data.exam_texts, data.exam_labels, strict=True)
        ),
        encoding="utf-8",
    )
    coreset = [{"text": data.texts[i], "label": data.labels[i]} for i in range(200)]
    receipt = write(tmp_path / "r.json", {"coreset": coreset})
    assert main(["local", str(batch), str(receipt), str(exam)]) == MATCH
    out = json.loads(capsys.readouterr().out)
    assert out["gain_beyond_noise"] > 0
    assert out["exam_removed"] == 0
    coreset[0] = {"text": "a row the client never sent", "label": data.labels[0]}
    write(receipt, {"coreset": coreset})
    assert main(["local", str(batch), str(receipt), str(exam)]) == BAD_INPUT
    assert "not in your batch" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("content", "message"),
    [("not json", "not valid JSON"), ("[1]", "expected a JSON object"), ("{}", "'task' must be")],
)
def test_unusable_round_files_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str, message: str
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(content, encoding="utf-8")
    receipt = write(tmp_path / "r.json", {})
    assert main(["round", str(bad), str(receipt)]) == BAD_INPUT
    assert message in capsys.readouterr().err


def test_a_round_file_nested_too_deep_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")
    assert main(["round", str(deep), str(write(tmp_path / "r.json", {}))]) == BAD_INPUT
    assert "nested too deep" in capsys.readouterr().err


def test_a_round_file_of_tiny_values_is_refused_before_parsing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flood = tmp_path / "flood.json"
    flood.write_text('{"batch": [' + "1," * 2_000_001 + "1]}", encoding="utf-8")
    assert main(["round", str(flood), str(write(tmp_path / "r.json", {}))]) == BAD_INPUT
    assert "JSON values" in capsys.readouterr().err


@pytest.mark.parametrize("number", ["NaN", "1e400"])
def test_a_receipt_with_a_number_out_of_range_exits_2(tmp_path: Path, number: str) -> None:
    round_file, _, _ = files_a(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text('{"version": ' + number + "}", encoding="utf-8")
    assert main(["round", str(round_file), str(bad)]) == BAD_INPUT


def test_a_huge_pick_size_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    round_file, receipt_file, obj = round_b_files(tmp_path)
    obj["pick_size"] = 10**400
    write(round_file, obj)
    assert main(["round", str(round_file), str(receipt_file)]) == BAD_INPUT
    assert "pick size" in capsys.readouterr().err


def test_an_oversized_csv_field_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    batch = tmp_path / "big.csv"
    batch.write_text("text,label\n" + "x" * 200_000 + ",a\n", encoding="utf-8")
    receipt = write(tmp_path / "r.json", {"coreset": [{"text": "x", "label": "a"}]})
    assert main(["local", str(batch), str(receipt), str(batch)]) == BAD_INPUT
    assert "not a usable CSV row" in capsys.readouterr().err


def test_canary_marks_must_be_known_kinds() -> None:
    obj = round_record(round_a())
    canary = obj["canary"]
    assert isinstance(canary, list)
    canary[0] = "something_else"
    with pytest.raises(ValueError, match="one mark per batch row"):
        round_from_json(obj)


def test_the_package_never_runs_or_unpickles_input() -> None:
    source = Path(__file__).parents[1] / "src" / "winnow"
    forbidden = re.compile(r"\b(pickle|marshal|shelve|joblib|eval|exec|__import__|subprocess)\b")
    hits = [
        f"{path.name}:{n}"
        for path in source.rglob("*.py")
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if forbidden.search(line)
    ]
    assert hits == []


@pytest.mark.parametrize("name", ["a", "b"])
def test_the_example_rounds_match_on_every_platform(name: str) -> None:
    fixtures = Path(__file__).parent / "fixtures"
    args = ["round", str(fixtures / f"round_{name}.json"), str(fixtures / f"receipt_{name}.json")]
    assert main(args) == MATCH


def test_a_long_string_is_scanned_in_linear_time(tmp_path: Path) -> None:
    big = tmp_path / "big.json"
    big.write_text('{"a": "' + "x" * 32_000_000 + '"}', encoding="utf-8")
    start = time.perf_counter()
    assert read_json(big) == {"a": "x" * 32_000_000}
    assert time.perf_counter() - start < 5


def test_escaped_quotes_do_not_count_as_json_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("winnow.receipt.MAX_JSON_VALUES", 2)
    path = tmp_path / "escaped.json"
    path.write_text('{"a": "q\\", [[{{,,", "b": 1}', encoding="utf-8")
    assert read_json(path) == {"a": 'q", [[{{,,', "b": 1}


def test_a_rejected_whole_batch_pick_does_no_near_duplicate_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_args: object) -> float:
        msg = "a rejected pick must not reach near-duplicate work"
        raise AssertionError(msg)

    monkeypatch.setattr("winnow.scoring.near_dup_ratio", refuse)
    monkeypatch.setattr("winnow.receipt.near_dup_ratio", refuse, raising=False)
    rnd = round_a()
    receipt = make_receipt(prepare(rnd), round_record(rnd), HOTKEY, list(range(len(rnd.batch))))
    score = receipt["score"]
    hygiene = receipt["hygiene"]
    assert isinstance(score, dict)
    assert isinstance(hygiene, dict)
    assert "exactly 200 rows" in str(score["reason"])
    assert hygiene["canaries_let_in"] == hygiene["canaries_planted"]


def test_a_receipt_with_broken_unicode_names_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    round_file, _, _ = files_a(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text('{"version": 2, "hotkey": "\\ud800"}', encoding="utf-8")
    assert main(["round", str(round_file), str(bad)]) == BAD_INPUT
    assert "not valid Unicode" in capsys.readouterr().err


# subnet rounds: the published file, and what the chain revealed for it


def subnet_files(
    tmp_path: Path,
) -> tuple[Path, Path, dict[str, JSONValue], dict[str, JSONValue]]:
    sealed = open_round(draft_a(), ROUND_SECRET, SEED_PULSE, [("hk-p", ZEPHYR)])
    answers = {"hk-a": (60, SKILLED), "hk-b": (61, range(100, 300))}
    closed = close_round(sealed, answers, top=("hk-a", "hk-b"))
    obj = published(closed, score_round(closed), ChainPlace(831, "hk-validator", CLOSE_BLOCK + 21))
    revealed: list[JSONValue] = [
        {"hotkey": hotkey, "block": answer.block, "bitmap": answer.bitmap.hex()}
        for hotkey, answer in sorted(closed.answers.items())
    ]
    copies: list[JSONValue] = [
        {"hotkey": hotkey, "block": copy.block, "data": copy.data.hex()}
        for hotkey, copy in sorted(closed.copies.items())
    ]
    chain: dict[str, JSONValue] = {
        "format": CHAIN_FORMAT,
        "header": {**sealed.header.record(), "block": HEADER_BLOCK},
        "seed_pulse": SEED_PULSE.record(),
        "secret": ROUND_SECRET.hex(),
        "close_block": CLOSE_BLOCK,
        "close_pulse": CLOSE_PULSE.record(),
        "answers": revealed,
        "copies": copies,
    }
    return write(tmp_path / "round.json", obj), write(tmp_path / "chain.json", chain), obj, chain


def test_a_published_subnet_round_matches_with_and_without_the_chain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    round_file, chain_file, _, _ = subnet_files(tmp_path)
    assert main(["subnet", str(round_file)]) == MATCH
    alone = json.loads(capsys.readouterr().out)
    assert (alone["match"], alone["chain_checked"]) == (True, False)
    assert main(["subnet", str(round_file), "--chain", str(chain_file)]) == MATCH
    assert json.loads(capsys.readouterr().out)["chain_checked"] is True


def test_an_invented_subnet_score_is_caught(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    round_file, _, obj, _ = subnet_files(tmp_path)
    scores = obj["scores"]
    assert isinstance(scores, dict)
    curators = scores["curators"]
    assert isinstance(curators, dict)
    curators["hk-b"] = {**cast("dict[str, JSONValue]", curators["hk-b"]), "score": 0.99}
    write(round_file, obj)
    assert main(["subnet", str(round_file)]) == MISMATCH
    assert json.loads(capsys.readouterr().out)["differences"][0].startswith("curators hk-b:")


def test_a_secret_that_does_not_give_the_sealed_hash_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    round_file, _, obj, _ = subnet_files(tmp_path)
    obj["secret"] = bytes(32).hex()
    write(round_file, obj)
    assert main(["subnet", str(round_file)]) == BAD_INPUT
    assert "header in the file" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("field", "start"),
    [
        ("header", "header"),
        ("seed_pulse", "seed_pulse"),
        ("close_block", "close_block"),
        ("answers", "answer of"),
        ("copies", "copy of hk-p"),
    ],
)
def test_a_round_file_that_disagrees_with_the_chain_is_caught(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], field: str, start: str
) -> None:
    round_file, chain_file, _, chain = subnet_files(tmp_path)
    if field == "header":
        chain["header"] = {**cast("dict[str, JSONValue]", chain["header"]), "block": 49}
    elif field == "seed_pulse":
        # the chain's first pulse after the header is not the one the validator used
        chain["seed_pulse"] = Pulse(99, bytes(32)).record()
    elif field == "close_block":
        chain["close_block"] = CLOSE_BLOCK + 10
    else:
        chain[field] = []
    write(chain_file, chain)
    assert main(["subnet", str(round_file), "--chain", str(chain_file)]) == MISMATCH
    differences = json.loads(capsys.readouterr().out)["differences"]
    assert any(d.startswith(start) for d in differences)


def registry_file(tmp_path: Path, obj: dict[str, JSONValue], change: str | None) -> Path:
    from winnow.rounds import read_round_file, registry_row  # noqa: PLC0415 - this test alone

    closed = read_round_file(obj)
    line = json.loads(json.dumps(registry_row(closed, score_round(closed)), sort_keys=True))
    planted = line["planted"][0]
    if change in {"harm", "blocked"}:
        planted[change] = 0.5
    elif change == "copy":
        planted["copy"] = "the copy on chain is not this recipe"
    elif change == "dropped":
        line["dropped"] = {"hk-x": "invented"}
    other = {**line, "index": line["index"] + 1}
    lines = [other] if change == "missing" else [line, other]
    path = tmp_path / "registry.jsonl"
    path.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("change", "start"),
    [
        (None, None),
        ("harm", "registry planted"),
        ("blocked", "registry planted"),
        ("copy", "registry planted"),
        ("dropped", "registry dropped"),
        ("missing", "registry: 0 lines"),
    ],
)
def test_the_registry_line_of_a_round_is_checked_whole(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], change: str | None, start: str | None
) -> None:
    round_file, _, obj, _ = subnet_files(tmp_path)
    registry = registry_file(tmp_path, obj, change)
    code = main(["subnet", str(round_file), "--registry", str(registry)])
    report = json.loads(capsys.readouterr().out)
    assert report["registry_checked"] is True
    if start is None:
        assert (code, report["differences"]) == (MATCH, [])
    else:
        assert code == MISMATCH
        assert any(d.startswith(start) for d in report["differences"])


def test_a_subnet_file_without_scores_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    round_file, _, obj, _ = subnet_files(tmp_path)
    del obj["scores"]
    write(round_file, obj)
    assert main(["subnet", str(round_file)]) == BAD_INPUT
    assert "'scores' must be dict" in capsys.readouterr().err
