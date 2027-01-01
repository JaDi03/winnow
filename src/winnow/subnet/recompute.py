"""Read what the chain holds for a published round into the file judge.py compares it with.

    python -m winnow.subnet.recompute ROUND_FILE --network test -o CHAIN_FILE
    python scripts/judge.py subnet ROUND_FILE --chain CHAIN_FILE

It only reads the chain: the round's header and secret, the drand pulses and every sealed answer
the chain revealed. It exits with 0 when it wrote the file and 2 when the round file or the
chain could not be read. Linux or WSL with the subnet extra; judge.py runs on any system.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from winnow.receipt import read_json
from winnow.rounds import read_place, read_round_file
from winnow.subnet.onchain import chain_file, where_of

if TYPE_CHECKING:
    from collections.abc import Sequence

    from winnow.canonical import JSONValue
    from winnow.subnet.onchain import Chain

WRITTEN, UNUSABLE = 0, 2


async def chain_record(chain: Chain, round_obj: dict[str, JSONValue]) -> dict[str, JSONValue]:
    """Return the winnow-subnet-chain/1 file for a published round, read from `chain`."""
    closed = read_round_file(round_obj)
    return await chain_file(chain, where_of(closed, read_place(round_obj)))


async def _read(network: str, round_obj: dict[str, JSONValue]) -> dict[str, JSONValue]:
    import bittensor as bt  # noqa: PLC0415 - the SDK installs only with the subnet extra

    from winnow.subnet.onchain import SdkChain  # noqa: PLC0415

    async with bt.Subtensor(network) as client:
        return await chain_record(SdkChain(client), round_obj)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the chain file of one round; return the exit code."""
    parser = argparse.ArgumentParser(prog="python -m winnow.subnet.recompute", description=__doc__)
    parser.add_argument("round_file", type=Path, help="the file the coordinator published")
    parser.add_argument("--network", required=True, help="test, finney, local or a ws:// URL")
    parser.add_argument("-o", "--out", type=Path, required=True, help="where to write it")
    args = parser.parse_args(argv)
    try:
        record = asyncio.run(_read(args.network, read_json(args.round_file)))
    except Exception as exc:  # noqa: BLE001 - a file or chain it cannot read is unusable input
        sys.stderr.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n")
        return UNUSABLE
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"wrote {args.out}\n")
    return WRITTEN


if __name__ == "__main__":
    raise SystemExit(main())
