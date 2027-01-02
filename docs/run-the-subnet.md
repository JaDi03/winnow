# Run the subnet

This guide runs Winnow's subnet. There is a validator that builds each round (the coordinator), the five reference miners, and an independent validator that checks every round the coordinator publishes. It runs on Linux or WSL, because the Bittensor SDK publishes no Windows build.

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and, for the local chain, [Docker](https://docs.docker.com/engine/install/).

## 1. Install

```bash
git clone https://github.com/JaDi03/winnow.git
cd winnow
uv sync --locked --extra subnet
```

## 2. On a local chain

The official local chain image runs four validator nodes in one container. In a test run they used 1.7 GiB when they started and were killed at a 2,000 MB limit within four minutes, so leave the chain more than 2 GB, plus about 1 GB for the seven neurons.

```bash
uv run --locked --extra subnet python -m winnow.subnet.sn13 data/sn13-sample --sample
scripts/localnet.sh
uv run --locked --extra subnet python -m winnow.subnet.owner localnet
scripts/run.sh .state/localnet/subnet.env miners
scripts/run.sh .state/localnet/subnet.env coordinator
```

The first command builds the data pool the coordinator draws rounds from. It downloads three pinned chunks of a public Reddit dataset from Bittensor's SN13 on Hugging Face and keeps the rows the evaluator's thresholds were measured on. It checks that they hash to the pinned pool of 1,848,952 rows, then writes only a sample: the first 3,000 rows of each of the 12 largest communities, 36,000 rows with their own pinned hash. The sample is enough for both kinds of round and keeps the coordinator small. Only a local chain accepts it: on any other network the coordinator refuses it, because miners could learn 36,000 public rows by heart. The download took 3 minutes in a test run.

The same command writes `corpus.parquet` next to the sample: the public rows the `skilled` miner learns each type B domain from (step 3 says more). It is the same file the full pool gets, because it comes from two other chunks and holds no row of the pool. With the sample, each type A round gives a poison task to one of the two poisoners, drawn by the round secret: its poison reserve of 19,000 rows holds one share of 10,000.

`scripts/localnet.sh` starts the official local chain image (`ghcr.io/raofoundation/subtensor-localnet`) with blocks of 0.25 seconds, reachable only from this machine. It sets no memory limit unless you give one in `LOCALNET_MEMORY`: at 1,200 MB the chain stopped answering within seven minutes and the kernel killed it. `owner localnet` then creates throwaway wallets without passwords in `.state/localnet/wallets` and funds them from the local chain's development account. A new local subnet runs 10-block epochs and the chain refuses owner changes in the 10 blocks before each epoch, so `owner localnet` narrows that window to 2 blocks with the development account, which is the local chain's sudo. It registers and starts a subnet, sets it up as step 3 describes, and registers the five miners and an independent validator, which gets stake so it can set weights. It writes what the other commands need to `.state/localnet/subnet.env`.

In a second terminal, start the independent validator:

```bash
scripts/run.sh .state/localnet/subnet.env independent
```

A round lasts 170 blocks, about 45 seconds here. When one closes, the coordinator logs `round 0 (A) closed at block ...`, writes `.state/rounds/0.json` and adds a line to `.state/rounds/registry.jsonl`. It serves both over HTTP too, at `/rounds/0` and `/rounds/registry`. The independent validator logs `round 0 counted` once its own scores match. Anyone can recompute that round from the chain, and check its line in the registry:

```bash
uv run --locked --extra subnet python -m winnow.subnet.recompute .state/rounds/0.json --network local -o .state/chain-0.json
uv run python scripts/judge.py subnet .state/rounds/0.json --chain .state/chain-0.json --registry .state/rounds/registry.jsonl
```

`judge.py` prints `"match": true`. To stop, press Ctrl+C in both validator terminals, then run `scripts/run.sh .state/localnet/subnet.env stop` and `scripts/localnet.sh stop`. `scripts/run.sh ... miners` refuses to start the miners while the ones it started before still run.

The independent validator and `recompute` read each round back from the chain, starting at the block its header went in. The local nodes keep the state of only the last 256 finalized blocks, and a round spends at least 190 of them between its header and the end of its reveal window. With 0.25-second blocks that leaves about 16 seconds to read a closed round, so the independent validator can miss rounds and `recompute` has the same 16 seconds. With real 12-second blocks (`FAST_BLOCKS=0 scripts/localnet.sh`) it leaves about 13 minutes, and a round lasts 34 minutes. The public testnet endpoint still served state from a million blocks back on 2026-12-31, so this limit does not apply there.

## 3. On your own subnet on testnet

You need the coldkey that owns the subnet, and a second coldkey with five hotkeys named `skilled`, `baseline`, `cheater`, `poisoner` and `invalid`, with enough test TAO for five registrations. The miners cannot sit under the owner's coldkey: the chain burns the emission of a miner there, and `register` refuses it.

The coordinator needs the full pool here. In a test run on testnet, building the pool peaked at 2,344 MB, the running coordinator held about 2,260 MB in memory and swap together, and the five miners peaked between 169 and 349 MB each. Together the coordinator and the miners need about 3,500 MB. That run fit in 2,910 MB of memory because the machine had 2 GB of swap.

```bash
uv run --locked --extra subnet python -m winnow.subnet.sn13 data/sn13
uv run --locked --extra subnet python -m winnow.subnet.owner configure --network test --netuid <your netuid> --wallet <owner wallet> --dry-run
uv run --locked --extra subnet python -m winnow.subnet.owner configure --network test --netuid <your netuid> --wallet <owner wallet>
uv run --locked --extra subnet python -m winnow.subnet.owner register --network test --netuid <your netuid> --wallet <miner wallet> --max-burn-tao 0.1
```

The first command also downloads two more pinned chunks and writes `corpus.parquet` next to the pool, with its hash in `manifest.json`. It holds 5,000 rows of each of the 5 communities type B rounds rotate among (`CATALOG` in `src/winnow/rounds.py`) and 20,000 rows of other communities, 6.3 MB. The command keeps only those rows as it reads the chunks and leaves out every row whose text is in the pool, so no corpus row is in a round. It checks the corpus against its pinned hash before it writes anything. The whole command took 2 minutes 33 seconds in a test run and used at most 2.3 GB of memory. The `skilled` miner reads the file from `POOL_DIR` when it starts and learns from it the domain each type B task names, leaving out any corpus row that is also in its view or in the spec. Loading it took 2.2 seconds and added 204 MB to the process in a test run. Without the file, or with a file of another hash, the miner logs that it ranks type B rows by the spec and keeps running. A miner on another machine gets the file by running the same command there.

In each type A round, every poisoner with a task gets its own share of 10,000 rows of the poison reserve, and no row goes to two poisoners. The full pool's reserve of 72,179 rows holds 7 shares, so when more poisoners ask, the round secret draws the 7 that get a task; the others get none that round, and no strike. A poisoner can check its share once the round is published: `poison_shares` in `src/winnow/rounds.py`, run with the revealed secret and the file's list of poisoners, gives back the rows its task carried.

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

`configure` stops before signing in four cases: the coldkey does not own the subnet, the subnet has gamma shares, the chain lacks one of these settings, or the chain's current floor for the validator share is above 0.40. The chain may also refuse a change, for example one made again too soon. Then `configure` prints the chain's message and exits with 1. The changes that need the refused one wait, and the others still go. Run it again later: it reads the chain first, so it only sends what is still missing. `register` skips the hotkeys already on the subnet and never pays more than `--max-burn-tao` for one registration.

Then copy `.env.example` to `.env`, fill it in and start the neurons the same way:

```bash
scripts/run.sh .env miners
scripts/run.sh .env coordinator
```

`OWNER_HOTKEY` must name the hotkey the metagraph gives as the subnet's owner hotkey. The miners take tasks only from that hotkey, and the coordinator refuses to start with any other. The miners publish `EXTERNAL_IP`, and the coordinator must be able to reach that address. With `auto`, they publish this machine's LAN address, which works when the coordinator runs on the same network. Reachable from the internet, put them behind a reverse proxy that times out slow requests and caps connections per address: uvicorn, which serves them, keeps open a connection that never sends a byte. Section 4 sets one up.

An independent validator needs its own hotkey registered on the subnet and a validator permit. The chain hands out permits at each epoch to at most `max_validators` hotkeys, by stake. Register it with `btcli`, which the Bittensor SDK installs:

```bash
uv run --locked --extra subnet btcli subnets register --network test --netuid <your netuid> --wallet <independent wallet> --wallet-hotkey <its hotkey>
```

While the subnet has fewer UIDs than `max_validators`, registering is enough: every hotkey gets a permit at the next epoch. On NetUID 831, with 7 UIDs and `max_validators` 64, the independent validator had its permit without any stake added. Check both numbers, and the permit, in the metagraph:

```bash
uv run --locked --extra subnet btcli subnets metagraph <your netuid> --network test --json > metagraph.json
python3 -c "import json; d = json.load(open('metagraph.json')); print(d['num_uids'], d['max_validators'], d['validator_permit'][d['hotkeys'].index('<its hotkey ss58 address>')])"
```

Only when the subnet has as many UIDs as `max_validators` does the hotkey need more stake than the others. Stake goes through the subnet's pool, and in a small pool a large stake moves the price so far that the chain refuses it with `SlippageTooHigh`: on NetUID 831, whose pool held about 1 TAO, `--amount-tao 1` was refused. Add stake with `btcli stake add --network test --netuid <your netuid> --wallet <independent wallet> --hotkey <its hotkey's ss58 address> --amount-tao <stake>`.

Set `INDEPENDENT_WALLET`, `INDEPENDENT_HOTKEY` and `COORDINATOR_HOTKEY` (the owner hotkey's ss58 address) in its `.env`, then run `scripts/run.sh .env independent`. It downloads each round from the address the coordinator publishes, `EXTERNAL_IP` and `COORDINATOR_PORT`, so that address must be reachable from where the independent runs. It signs each download with its hotkey: the coordinator serves a round with a client's batch only to a validator with a permit, so without one the independent cannot count those rounds.

## 4. On a server, 24/7

This runs the coordinator, the five miners and an independent validator on one Ubuntu 24.04 server, each as a systemd service behind nginx. It was written for a server with 8 GB of memory: in the test run of section 3, the coordinator and the miners needed about 3,500 MB together.

In the server's firewall, or the one your provider puts in front of it, open port 22 to your own address only and ports 8090 to 8095 to everyone. nginx listens on those six ports and forwards each one to its neuron on `127.0.0.1`, at the same port plus 10000. It forwards only the routes the neurons serve, each with its own method, and answers 404 to any other path. It reads each request whole before a neuron sees it. It closes a new connection that sends nothing for 10 seconds, and an idle kept-alive one after 15. A body can still arrive slowly, a piece every few seconds, so each address gets at most 4 open requests on each port, and no request cap is shared between addresses: a slow client never takes the coordinator's places. nginx cannot count a connection before its request header arrives, so a firewall rule in front of it (`deploy/nftables/winnow.nft`) refuses a 33rd open connection from one address to these ports. Without it, one address could use up every connection nginx has. None of these caps counts the server's own addresses. The coordinator calls the miners from there, and anyone can publish this server's address for more hotkeys, so the coordinator would otherwise hit its own caps. The bodies it accepts are capped at the miners' own limits, 4 MiB for `/curate` and 32 MiB for `/poison`, and at 8 MiB for a client's batch on `/audit`. A `GET` with a body is refused before it is read. After a burst of 120, one address can fetch at most 12 round files a minute, each at about 1 MB a second. One address can send 3 batches in a row and then one every 10 seconds, and ask about its jobs 21 times in a row and then 12 times a minute.

The neurons sign with their hotkeys and need only the public half of each coldkey. Keep the coldkeys on your own machine and run `configure`, `register` and the independent validator's registration there, as section 3 shows. The independent validator needs a coldkey of its own, made with `btcli wallet new-coldkey` and `btcli wallet new-hotkey` and funded with test TAO before it registers. Stop any other copy of these neurons before you start them on the server: two copies of one hotkey keep publishing their own addresses over each other.

On the server, clone the repository, build the full pool, and put there only what the neurons use:

```bash
git clone https://github.com/JaDi03/winnow.git
cd winnow
uv run --locked --extra subnet python -m winnow.subnet.sn13 data/sn13
uv run --locked --extra subnet btcli wallet regen-coldkeypub --wallet <wallet> --ss58 <its coldkey address> --public-key <its public key>
uv run --locked --extra subnet btcli wallet regen-hotkey --wallet <wallet> --wallet-hotkey <hotkey>
```

Run `regen-coldkeypub` once for each wallet: the owner's, the miners' and the independent validator's. The btcli the lockfile installs, 11.3.11, refuses a legacy ss58 address without `--public-key`, the coldkey's public key in hex. Both values are in the wallet's `coldkeypub.txt` on your own machine, as `ss58Address` and `publicKey`.

Run `regen-hotkey` once for each of the seven hotkeys: the owner hotkey, the five miner hotkeys and the independent validator's. It asks for the hotkey's mnemonic at the terminal, so the mnemonic never lands in your shell history. If you no longer have a hotkey's mnemonic, copy that wallet's hotkey files from your machine instead. From the wallets folder there, with the server's key:

```bash
cd ~/.bittensor/wallets
tar -cf - <wallet>/hotkeys | ssh -i <server key> <user>@<server address> 'mkdir -p ~/.bittensor/wallets && tar -C ~/.bittensor/wallets -xf - && chmod 600 ~/.bittensor/wallets/*/hotkeys/*'
```

This copies every hotkey of that wallet, each with its `pub.txt`, and leaves them readable only by your user on the server.

Copy `.env.example` to `.env` and fill it in as section 3 says, with three differences: `EXTERNAL_IP` is the server's public address, `HOST=127.0.0.1` and `LISTEN_PORT_OFFSET=10000`. Give the server a public address that does not change when it restarts. A neuron publishes its address again when it starts and the address has changed, but until it restarts, validators reach the old one. Then install and start everything:

```bash
scripts/install-server.sh
journalctl -f -u 'winnow-*'
```

`install-server.sh` asks for sudo. It checks that `HOST` and `LISTEN_PORT_OFFSET` have those values, that `COORDINATOR_PORT` is 8090, that `POOL_DIR` holds a pool and that `EXTERNAL_IP` is an IPv4 address. It cannot tell whether that address is the public one: with a private address, no validator elsewhere can reach the neurons. It then installs nginx and nftables, writes the server's own addresses (`EXTERNAL_IP` and those of `hostname -I`) where the caps leave them out, loads the connection cap as the `winnow-firewall` service, writes the services with this clone's folder and your user, and starts them. It also starts the independent validator when `.env` sets `INDEPENDENT_WALLET`. A service that fails starts again after 30 seconds, as many times as it takes, so an outage of the chain never leaves it stopped. Each one has a memory ceiling: 3 GB for the coordinator, 1 GB for each miner and 2 GB for the independent validator. The logs show the same lines as on a local chain, `round 0 (A) closed at block ...` and `round 0 counted`.

Clients send batches with an API key ([Send a batch](client.md)). Make one for each client in the clone's folder on the server:

```bash
uv run --locked --extra subnet python -m winnow.subnet.owner api-key new <name>
```

It prints the key once. Hand it to the client with the service address, `http://<EXTERNAL_IP>:8090`. The coordinator keeps only the SHA-256 hash of each key, in `API_KEYS_PATH`, and reads that file on every request: `api-key revoke <name>` takes effect at once, and `api-key list` prints the names. If `.env` moves `API_KEYS_PATH`, pass the same path with `--keys-path`. Each key holds at most 3 batches at a time, and the coordinator at most 50. A batch takes the next round in place of a synthetic one. Its rows stay in `JOBS_DIR`, and its round file in the `client` folder of `ROUNDS_DIR`, until the first round that starts a week after its job ends.

To update, run `git pull` and then `scripts/install-server.sh` again. To stop every neuron, run `sudo systemctl stop winnow.target`.
