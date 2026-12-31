# Winnow

Pick the rows of a text batch that teach a model the most, and prove it.

Winnow is a Bittensor subnet being built for Track 1 ("Build a Subnet") of the 2026 Bittensor Global Hackathon. A team brings a dirty batch of text. Miners compete to return the small subset that teaches a model the most, while a second group of miners plants poison the first group must catch. A deterministic validator trains a small model on each pick, scores it on an exam the miners never see, and the team gets a receipt it can recompute on its own machine.

This repository holds the project baseline: tooling, checks and CI. The subnet code is not written yet.

## How to run

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs the pinned Python 3.12 for you.

```bash
git clone <this repo> winnow
cd winnow
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

It works when the last three commands print no errors.

## Built with

- **[uv](https://docs.astral.sh/uv/)**: Python version, dependencies and lockfile.
- **[Ruff](https://docs.astral.sh/ruff/)**: linting and formatting.
- **[mypy](https://mypy.readthedocs.io/)**: strict type checking.

```
src/winnow/   the Python package (empty for now)
```

## License

[MIT](LICENSE)
