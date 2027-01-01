from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from conftest import CLOSE_BLOCK
from test_onchain import NETUID, SECRET_BLOCK, VALIDATOR, honest_round, run, write_round

from winnow import judge
from winnow.rounds import ChainPlace, published, score
from winnow.subnet.onchain import REVEAL_WINDOW, ChainError
from winnow.subnet.recompute import UNUSABLE, chain_record, main

if TYPE_CHECKING:
    from pathlib import Path


def test_the_chain_file_of_a_closed_round_passes_judge(tmp_path: Path) -> None:
    closed = honest_round()
    obj = published(closed, score(closed), ChainPlace(NETUID, VALIDATOR, SECRET_BLOCK))
    record = run(chain_record(write_round(closed), obj))
    round_path, chain_path = tmp_path / "round.json", tmp_path / "chain.json"
    round_path.write_text(json.dumps(obj), encoding="utf-8")
    chain_path.write_text(json.dumps(record), encoding="utf-8")
    assert judge.main(["subnet", str(round_path), "--chain", str(chain_path)]) == judge.MATCH


def test_a_round_whose_reveal_window_is_open_is_not_read() -> None:
    closed = honest_round()
    obj = published(closed, score(closed), ChainPlace(NETUID, VALIDATOR, SECRET_BLOCK))
    chain = write_round(closed)
    chain.at = CLOSE_BLOCK + REVEAL_WINDOW - 1
    with pytest.raises(ChainError, match="reveal window ends at block"):
        run(chain_record(chain, obj))


def test_a_round_file_it_cannot_read_exits_with_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "chain.json"
    assert main([str(tmp_path / "missing.json"), "--network", "local", "-o", str(out)]) == UNUSABLE
    assert "FileNotFoundError" in capsys.readouterr().err
    assert not out.exists()
