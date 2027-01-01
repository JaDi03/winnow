# Run the subnet

This guide runs Winnow's subnet. There is a validator that builds each round (the coordinator), the five reference miners, and an independent validator that checks every round the coordinator publishes. It runs on Linux or WSL, because the Bittensor SDK publishes no Windows build.

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), [Docker](https://docs.docker.com/engine/install/) for the local chain, and about 2.5 GB of free memory. Building and scoring rounds on the real data pool peaked at 2.2 GB in a test run.

## 1. Install and build the data pool

```bash
git clone https://github.com/JaDi03/winnow.git
cd winnow
uv sync --locked --extra subnet
uv run --locked --extra subnet python -m winnow.subnet.sn13 data/sn13
```

The last command downloads three pinned chunks of a public Reddit dataset from Bittensor's SN13 on Hugging Face and keeps the rows the thresholds were measured on. Then it checks the hash of the result, so every coordinator draws rounds from the same 1,848,952 rows. It took 3 minutes in a test run.

## 2. On a local chain

```bash
scripts/localnet.sh
uv run --locked --extra subnet python -m winnow.subnet.owner localnet
scripts/run.sh .state/localnet/subnet.env miners
scripts/run.sh .state/localnet/subnet.env coordinator
```

`scripts/localnet.sh` starts the official local chain image (`ghcr.io/raofoundation/subtensor-localnet`) with blocks of 0.25 seconds, reachable only from this machine. `owner localnet` then creates throwaway wallets without passwords in `.state/localnet/wallets` and funds them from the local chain's development account. It registers and starts a subnet, sets it up as step 3 describes, and registers the five miners and an independent validator, which gets stake so it can set weights. It writes what the other commands need to `.state/localnet/subnet.env`.

In a second terminal, start the independent validator:

```bash
scripts/run.sh .state/localnet/subnet.env independent
```

A round lasts 150 blocks, about 40 seconds here. When one closes, the coordinator logs `round 0 (A) closed at block ...`, writes `.state/rounds/0.json` and adds a line to `.state/rounds/registry.jsonl`. The independent validator logs `round 0 counted` once its own scores match. Anyone can recompute that round from the chain:

```bash
uv run --locked --extra subnet python -m winnow.subnet.recompute .state/rounds/0.json --network local -o .state/chain-0.json
uv run python scripts/judge.py subnet .state/rounds/0.json --chain .state/chain-0.json
```

`judge.py` prints `"match": true`. To stop, press Ctrl+C in both validator terminals, then run `scripts/run.sh .state/localnet/subnet.env stop` and `scripts/localnet.sh stop`.

## 3. On your own subnet on testnet

You need the coldkey that owns the subnet, and a second coldkey with five hotkeys named `skilled`, `baseline`, `cheater`, `poisoner` and `invalid`, with enough test TAO for five registrations. The miners cannot sit under the owner's coldkey: the chain burns the emission of a miner there, and `register` refuses it.

```bash
uv run --locked --extra subnet python -m winnow.subnet.owner configure --network test --netuid <your netuid> --wallet <owner wallet> --dry-run
uv run --locked --extra subnet python -m winnow.subnet.owner configure --network test --netuid <your netuid> --wallet <owner wallet>
uv run --locked --extra subnet python -m winnow.subnet.owner register --network test --netuid <your netuid> --wallet <miner wallet> --max-burn-tao 0.1
```

`--dry-run` prints each change and signs nothing. Without it, `configure` asks for the owner coldkey's password and writes only what differs from these settings:

| Setting | Value |
|---|---|
| `max_allowed_uids` | 128, because two mechanisms may hold at most 256 UIDs together |
| Mechanisms | 2: curators on `mechid` 0, poisoners on `mechid` 1 |
| Split between mechanisms | 75/25 (`[49151, 16384]` of 65,535) |
| Emission | owner 0.10, validators 0.40, miners 0.50 |
| `collateral_lock_share`, `collateral_drain_ratio` | 0.5 and 1.0: half of each registration price is locked as the miner's collateral |
| `liquid_alpha_enabled`, `commit_reveal_weights_enabled` | on |
| `weights_version` | the scoring code's version, so validators on older code are refused |
| Identity | the name Winnow, this repository and one line of description |

`configure` stops before signing in four cases: the coldkey does not own the subnet, the subnet has gamma shares, the chain lacks one of these settings, or the chain's current floor for the validator share is 0.40 or more. The chain may also refuse a change, for example one made again too soon. Then `configure` prints the chain's message and exits with 1. The changes that need the refused one wait, and the others still go. Run it again later: it reads the chain first, so it only sends what is still missing. `register` skips the hotkeys already on the subnet and never pays more than `--max-burn-tao` for one registration.

Then copy `.env.example` to `.env`, fill it in and start the neurons the same way:

```bash
scripts/run.sh .env miners
scripts/run.sh .env coordinator
```

The miners publish `EXTERNAL_IP`, and the coordinator must be able to reach that address. With `auto`, they publish this machine's LAN address, which works when the coordinator runs on the same network.
