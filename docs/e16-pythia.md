# E16: does a curated pick teach a real language model more?

The subnet scores every pick with small CPU models: Naive Bayes for labeled text and a bigram model for unlabeled text. E16 asks whether the same pick also helps a real transformer. It fine-tunes [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) twice on one closed type B round of NetUID 831: once on the rows the skilled curator sealed, once on rows drawn at random from the clean rows of the same view, with the same number of tokens. Both are scored on that round's exam, which no miner saw.

E16 is a separate experiment. It lives in `experiments/e16/`, nothing in `src/winnow/` imports it, and its one dependency, the Modal client, installs only with the `e16` extra.

## Results

Exam loss per token after two epochs, the mean of three seeds and its sample standard deviation (lower is better):

| Round | Domain | Before training | Curated | Random, same tokens |
|---|---|---|---|---|
| 1 | r/AITAH | 4.594 | 4.371 ± 0.002 | 4.489 ± 0.009 |
| 3 | r/AmIOverreacting | 4.695 | 4.471 ± 0.003 | 4.588 ± 0.003 |

The exam loss is measured every 5 steps. In both rounds the worst curated seed is below the best random seed at 5 of the 6 points. Each round used about 50 seconds of a T4 for its six runs.

Each round has its own folder, `experiments/e16/results/round-N/`. Its `results.json` holds the round number, the SHA-256 of the round file and of each lot, the Pythia commit, the seeds, the settings, every curve and the raw log of every run. The same logs are in `logs/`.

Earlier runs are kept in `results/earlier/`. A run of round 1 with five epochs showed both lots passing their best exam loss near the second epoch, which is why the runs above stop there. A first run of rounds 1 and 3 drew the random rows from the whole view, validator canaries included. Without the canaries the random lot does better, and the gap narrows: from 0.148 to 0.118 in round 1, and from 0.135 to 0.117 in round 3.

Two rounds are not a trend yet. New rounds add a folder each.

## How it works

`experiments/e16/prepare.py` reads a closed round file with the subnet's own code and takes each piece from the path the round's score used:

```python
scored = score(closed).curators[hotkey]
if scored.metric == 0.0:
    msg = f"round {sealed.draft.index} rejected the pick of {hotkey}: {scored.reason}"
    raise PrepareError(msg)
kept = scoring.prepare(view_round(sealed, curator, exam)).exam_kept
```

A pick the round rejected is refused, with the round's reason: sealed out of time, empty or malformed, letting hard canaries in, over the token budget, or a copy of an earlier pick. A pick the round accepted is used even when it did not beat the baseline, so no round is left out for its result. Its score goes into the manifest.

The random rows come from the clean rows of the same view, the ones without a validator canary, which are the rows the round's own random baseline draws from. They are drawn with seed 16 until they hold as many tokens as the curated rows. The exam is the round's exam after the rows that copy the batch are removed, the same exam the pick was scored on.

`experiments/e16/train_modal.py` runs on [Modal](https://modal.com). It counts each lot in Pythia's own tokens, trains both lots on the same number of 512-token blocks, and runs every lot and seed on its own T4. A lot that fills no full block is refused. The weights train in float32: the checkpoint is stored in float16, and AdamW on float16 weights turns the loss into NaN.

`experiments/e16/collect.py` writes the log of every run that finished. It writes `results.json` only when all six finished; if one failed, the command stops with the reason, and the round is run again. For each lot, `results.json` holds every final loss, their mean and their sample standard deviation.

## Reproduce a round

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and a Modal account. Modal asks for a payment method before it runs a GPU. One round is about a minute of T4 time, which Modal lists at $0.000150 a second.

The coordinator serves every closed round at the address it published on chain. Read that address from the metagraph, download the round and check it against the hash in `results.json`. The Bittensor SDK in the `subnet` extra installs on Linux or WSL:

```bash
git clone https://github.com/JaDi03/winnow.git
cd winnow
uv run --locked --extra subnet btcli subnets metagraph 831 --network test --json > metagraph.json
COORDINATOR=$(python3 -c "import json, ipaddress; d = json.load(open('metagraph.json')); a = d['axons'][d['hotkeys'].index(d['owner_hotkey'])]; print(f\"{ipaddress.ip_address(a['ip'])}:{a['port']}\")")
curl -o round-3.json "http://$COORDINATOR/rounds/3"
sha256sum round-3.json
```

The coordinator is the subnet's owner hotkey, and its axon holds the address as a number, which the second line turns into `ip:port`.

Build the two lots and the exam. The hotkey is the skilled curator's, UID 1 on NetUID 831:

```bash
uv sync --locked --extra e16
uv run python experiments/e16/prepare.py round-3.json 5Gx3v3AFALnspekMegvc43g2h7zeLDE4ggSfNRdiahnVKRh4 data-3
```

The printed manifest gives the SHA-256 of `curated.jsonl`, `random.jsonl` and `exam.jsonl`. They match the `lots` of `results.json` exactly, because the draw is seeded.

Then log in to Modal once and train:

```bash
uv run --extra e16 modal setup
uv run --extra e16 modal run experiments/e16/train_modal.py --data-dir data-3 --results-dir my-results
```

It writes `my-results/round-3/results.json` and the logs. The first line of each log names the torch and CUDA versions and the GPU the run got. Whether two runs on a GPU give the same losses to the last digit has not been checked; the lots and the exam are the same bytes every time.

Behind a proxy that re-signs TLS, Modal asks for the proxy's certificate in `MODAL_EXTRA_CA_CERT_FILE`.
