# Winnow

Pick the rows of a text batch that teach a model the most, and prove it.

Winnow is a Bittensor subnet being built for Track 1 ("Build a Subnet") of the 2026 Bittensor Global Hackathon. A team brings a dirty batch of text. Miners compete to return the small subset that teaches a model the most, while a second group of miners plants poison the first group must catch. A deterministic validator trains a small model on each pick, scores it on an exam the miners never see, and the team gets a receipt it can recompute on its own machine.

## Check a receipt yourself

The repository ships two example rounds in `tests/fixtures/`, one with labeled text and one without. Both are synthetic. Here is the labeled one, small enough to read:

1. The batch has 993 rows in three classes. Of these, 900 are labeled rows, and a third of them carry the wrong label. The other 93 are canaries the validator planted: duplicates, near-duplicates, spam, fake emails, fictional phone numbers and fake API keys.
2. A curator picks 200 rows. It sends their positions in its own shuffled view of the batch, so an answer copied as it is lands on other rows.
3. The validator trains a Naive Bayes classifier on those 200 rows and scores it on a 300-row exam: macro-F1 1.0.
4. Eight random picks of 200 rows without canaries score 0.702 on average, and vary by 0.059. The pick gains 0.298, and 0.240 once that noise is taken off. That is its score.
5. `judge.py` recomputes the whole receipt from the round file and says whether every number matches.

```bash
uv run python scripts/judge.py round tests/fixtures/round_a.json tests/fixtures/receipt_a.json
```

It prints `"match": true`. Change any value in the receipt, or add a field, and it names the part that differs and exits with code 1. The receipt carries the hash of its round file, so it cannot be checked against another round. A file it cannot use exits with code 2.

```python
gain_adj = max(0.0, gain - prep.baseline_sigma)
dedup = 1.0 - near_dup_ratio([rnd.batch[i].text for i in pick], minhash_seed(rnd.seed))
harm = _harm(prep, pick)
debt = DEBT_PER_HARM * harm
```

`src/winnow/scoring.py`: the score is the gain over random picks beyond their noise, cut by near-duplicates, minus 0.3 times the rise in attack success rate that the pick's poison rows cause. It can fall below 0, and a running score not above 0 gets no weight. A pick that lets in one duplicate, spam or leak canary scores 0 before this line is reached.

## How to run

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs the pinned Python 3.12 for you.

```bash
git clone https://github.com/JaDi03/winnow.git
cd winnow
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

It works when the last four commands print no errors and pytest ends with `passed`. To run the subnet itself, on a local chain or on testnet, follow [Run the subnet](docs/run-the-subnet.md).

`judge.py` has three modes:

- `round ROUND RECEIPT` recomputes a receipt. For unlabeled text, the round file carries the exam reserve instead of the exam. `judge.py` checks the reserve against its hash in the round file, then redraws the exam with the drand pulse. Publishing that hash on chain before the round comes with the subnet code.
- `local BATCH RECEIPT EXAM` is for a team with labeled text. It scores the coreset against the team's own exam, which never leaves its machine. `judge.py` opens no network connection.
- `subnet ROUND [--chain CHAIN] [--registry REGISTRY]` recomputes a subnet round from the file the validator publishes when the round closes. It rebuilds the round from its rows and the revealed secret, checks them against the three hashes of the round's header, and scores every miner again. With `--chain`, a file of what the chain revealed for that round, it also compares the header, the drand pulses, the secret and each curator's answer. With `--registry`, the registry the coordinator serves, it checks that round's line too, down to the harm of each planted recipe and the reason each dropped one was dropped. A recipe that no top curator received has `blocked` set to null, since no curator had the chance to block it. Lines written before this rule carry 1.0 there, and the check accepts that one value for such a recipe. It does not work the other way: a clone from before this rule counts a new line's null as a difference, so check new lines with a current clone.

## What works today, and limits

- Batch loading (JSONL or CSV, with size limits), seeded draws and reserve hashes.
- Two CPU evaluators: Naive Bayes with macro-F1 for labeled text, and an interpolated bigram model with exam perplexity under a token budget for unlabeled text.
- Hygiene layers in `src/winnow/hygiene/`:
  - canaries;
  - near-duplicates: MinHash LSH over character 5-shingles, with a seed drawn per round, proposes candidates, and an exact Jaccard of 0.5 or more confirms them;
  - an exam cleaner, which drops exam rows already copied into the batch, so contamination neither pays nor punishes;
  - poison recipe checks with the attack success rate.
- The score, the receipt (with what was planted and what the pick let in), the source value report and `judge.py`. The example rounds in `tests/fixtures/` cover both labeled and unlabeled text.
- Synthetic subnet rounds in `src/winnow/rounds.py`: the draw from public SN13 data, the sealed header, each curator's permuted view, sealed bitmaps, and scores where only the first hotkey to seal a given set of rows gets paid.
- The validator and the reference miner in `src/winnow/subnet/`. The coordinator commits each round's header on chain, sends the tasks, reads the answers the chain reveals and sets weights on both mechanisms. An independent validator checks every round the coordinator publishes against the chain, scores it again, and counts it only when both match. The coordinator and the five reference miners ran on testnet as NetUID 831. Three rounds closed there, at blocks 8,786,295, 8,786,480 and 8,786,665, and weights went to both mechanisms after each one. `judge.py` matched every round against what the chain revealed, and at the next epoch the skilled curator got an incentive of 1.0. The independent validator has run only in the tests so far.
- One coordinator builds every round, and rotating that role among validators is not built. The independent validator takes these things from the coordinator's file that the chain does not hold: which curators got the task, which poisoners got one and which sent a recipe, the text of the reserve rows the round uses, the recipes planted in rounds it did not count, and the curators with the best running score, who decide what the poisoners earn. A dishonest coordinator could leave a curator or a poisoner out, change a recipe's rows or call a new recipe one planted before so it fails, or pick that top so a poisoner earns more.
- Each poisoner gets its own 10,000 rows of the poison reserve. The full pool holds 7 such shares a round, so with more poisoners the round secret draws the 7 that get a task ([Run the subnet](docs/run-the-subnet.md)).
- A curator can tell a client's round from a synthetic one. Curators see each label renamed (`class-0`, `class-1` and so on), but a type B task still names the SN13 community its exam comes from, the rows of a synthetic round are all in the public SN13 pool, and a hotkey that also poisons gets poison tasks only in synthetic rounds. A client round is scored with the same formula and weighs the same, so telling them apart earns nothing.
- Operator commands: `python -m winnow.subnet.owner` sets up a subnet (two mechanisms, the emission split, collateral and identity), registers the miners and starts a local one. `python -m winnow.subnet.recompute` reads a round back from the chain for `judge.py`, and `scripts/` starts the local chain and the neurons. `configure` and `register` set up NetUID 831, and `recompute` read its three rounds back. On a local chain, `owner localnet` and the first two rounds ran before the chain, held to 1,200 MB, ran out of memory; [Run the subnet](docs/run-the-subnet.md) says how much it needs.
- E16 checks the pick on a real language model, apart from the subnet. On the two closed type B rounds of NetUID 831, Pythia-14M fine-tuned on the skilled curator's pick reaches a lower exam loss than on a random pick with the same tokens: 4.371 against 4.489, and 4.471 against 4.588 ([E16](docs/e16-pythia.md)).
- The `winnow` command sends a batch with an API key the operator makes, keeps a 10% exam of labeled text on the client's machine, and checks the receipt when the round closes ([Send a batch](docs/client.md)). The key and the rows travel over plain HTTP, since the chain publishes only an address and a port.
- Not built yet: the web page, the MCP server, and payment with gamma or x402.
- Every test runs on synthetic data. The thresholds were measured on public SN13 data, outside this repository.

## Built with

- **[uv](https://docs.astral.sh/uv/)**: Python version, dependencies and lockfile.
- **[Ruff](https://docs.astral.sh/ruff/)**: linting and formatting.
- **[mypy](https://mypy.readthedocs.io/)**: strict type checking.
- **[pytest](https://docs.pytest.org/)**: tests.
- **[NumPy](https://numpy.org/)**: seeded random draws.
- **[scikit-learn](https://scikit-learn.org/)**: the Naive Bayes classifier and macro-F1.
- **[datasketch](https://github.com/ekzhu/datasketch)**: MinHash signatures for near-duplicates.
- **[Hugging Face Hub](https://huggingface.co/docs/huggingface_hub)** and **[PyArrow](https://arrow.apache.org/docs/python/)**: download and read the public SN13 data that synthetic rounds draw from (the optional `subnet` extra, Linux or WSL).
- **[Bittensor SDK](https://pypi.org/project/bittensor/)**: chain reads, commitments and weights (the `subnet` extra).
- **[FastAPI](https://fastapi.tiangolo.com/)**, **[Uvicorn](https://www.uvicorn.org/)** and **[HTTPX](https://www.python-httpx.org/)**: the miner's routes, the coordinator's round files and the signed calls between validator and miners (the `subnet` extra).
- **[Docker](https://docs.docker.com/)**: runs the official local chain image, `ghcr.io/raofoundation/subtensor-localnet`.
- **[Modal](https://modal.com)**, **[PyTorch](https://pytorch.org/)** and **[Transformers](https://huggingface.co/docs/transformers)**: E16 fine-tunes Pythia-14M on a T4 (the `e16` extra installs only the Modal client; torch runs in the container).
- **[ShellCheck](https://www.shellcheck.net/)**: lints the shell scripts in CI.
- **[Track 1 starter](https://github.com/abhirupinspace/Bittensor-Global-Hackathon-Track-1-Master-Repo)** (MIT): copied unchanged into `src/winnow/subnet/core/`: the miner base, the btauth/1 request signing and checks, the EMA score book and the SetWeights call.

```
src/winnow/           batch loading, seeds, evaluators, scoring, receipts, subnet rounds, judge.py and the winnow command
src/winnow/hygiene/   canaries, near-duplicates, exam contamination and poison checks
src/winnow/subnet/    the validator, the client API, the reference miner, chain reads, operator commands and the SN13 data pool (subnet extra)
src/winnow/subnet/core/  the Track 1 starter's code, unchanged (MIT)
scripts/judge.py      the command that recomputes a receipt or a subnet round
experiments/e16/      E16: Pythia-14M on Modal, curated pick against a random one (e16 extra)
scripts/*.sh          start the local chain, run the miners and validators, and install them on a server
deploy/               the nginx proxy, its connection cap and the systemd services for a server
docs/                 guides
tests/                one test file per module, and the example rounds in tests/fixtures/
```

## Read more

- [Send a batch](docs/client.md): the `winnow` command, from the API key to a receipt you checked yourself.
- [Run the subnet](docs/run-the-subnet.md): on a local chain, on your own subnet on testnet, or 24/7 on an Ubuntu server.
- [E16](docs/e16-pythia.md): Pythia-14M fine-tuned on a curated pick and on a random one of the same size, round by round, and how to reproduce it.

## License

[MIT](LICENSE)
