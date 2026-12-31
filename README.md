# Winnow

Pick the rows of a text batch that teach a model the most, and prove it.

Winnow is a Bittensor subnet being built for Track 1 ("Build a Subnet") of the 2026 Bittensor Global Hackathon. A team brings a dirty batch of text. Miners compete to return the small subset that teaches a model the most, while a second group of miners plants poison the first group must catch. A deterministic validator trains a small model on each pick, scores it on an exam the miners never see, and the team gets a receipt it can recompute on its own machine.

The evaluator is being written now. Today the repository loads a batch from JSONL or CSV with size limits, derives every random draw (each miner's row order, the exam draw) from public values so anyone can redo it, and scores a pick with two small CPU models: a Naive Bayes classifier for labeled text (macro-F1 on the exam) and a bigram model for unlabeled text (perplexity on the exam). It also has the hygiene layers that score is guarded by:
- synthetic canaries (duplicates, spam, fake emails, fictional phone numbers and fake API keys);
- near-duplicate detection with MinHash;
- an exam cleaner that drops exam rows already copied into the batch;
- checks that a poison recipe is valid and really raises the attack success rate.

A curator's pick scores its gain over eight random picks of the same size, minus how much those eight vary. It drops to 0 if it lets in a single duplicate, spam or leak canary, and it shrinks with near-duplicates and with poison it lets through.

For each source in a pick (a month, a file, a community), the source value report gives what removing that source costs the model, minus what removing the same number of random rows costs.

The subnet code is not written yet.

## How to run

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs the pinned Python 3.12 for you.

```bash
git clone <this repo> winnow
cd winnow
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

It works when the last four commands print no errors and pytest ends with `passed`.

## Built with

- **[uv](https://docs.astral.sh/uv/)**: Python version, dependencies and lockfile.
- **[Ruff](https://docs.astral.sh/ruff/)**: linting and formatting.
- **[mypy](https://mypy.readthedocs.io/)**: strict type checking.
- **[pytest](https://docs.pytest.org/)**: tests.
- **[NumPy](https://numpy.org/)**: seeded random draws.
- **[scikit-learn](https://scikit-learn.org/)**: the Naive Bayes classifier and macro-F1.
- **[datasketch](https://github.com/ekzhu/datasketch)**: MinHash and LSH for near-duplicates.

```
src/winnow/   the Python package: batch loading, seeds, hashes and the two evaluators
src/winnow/hygiene/   canaries, near-duplicates, exam contamination and poison checks
tests/        one test file per module
```

## License

[MIT](LICENSE)
