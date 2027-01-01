"""E16 on Modal: fine-tune Pythia-14M on the curated pick and on the random pick, same budget.

Each lot trains with the same settings and the same number of steps, once per seed, on its own
T4. The exam loss per token is measured before the first step and every EVAL_EVERY steps, so
each run leaves a curve. Each round gets its own folder, round-N, with results.json and the raw
log of every run, written whatever they show, so more rounds can be added later.

Run: uv run --extra e16 modal run experiments/e16/train_modal.py --data-dir DIR --results-dir DIR
"""

from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING

import modal

if TYPE_CHECKING:
    from types import ModuleType

MODEL = "EleutherAI/pythia-14m"
# the model commit on HuggingFace, so every run trains the same weights
REVISION = "cf967c0a9a04383db6f7b1108d86b2962634b4ac"
LOTS = ("curated", "random")
SEEDS = (0, 1, 2)
BLOCK = 512
BATCH = 8
RESULTS_FORMAT = "winnow-e16/1"
# two epochs: on round 1, five epochs passed the best exam loss near the second one
EPOCHS = 2
LEARNING_RATE = 1e-4
EVAL_EVERY = 5

image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "torch==2.16.0", "transformers==5.27.1"
)
app = modal.App("winnow-e16", image=image)


def _texts(path: Path) -> list[str]:
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]


def _token_ids(tokenizer: object, rows: list[str]) -> list[int]:
    ids: list[int] = []
    for text in rows:
        ids.extend(tokenizer(text)["input_ids"])
        ids.append(tokenizer.eos_token_id)
    return ids


@app.function(timeout=600)
def count_blocks(texts: list[str]) -> int:
    """Return how many full blocks of Pythia tokens a lot fills, so both lots train alike."""
    from transformers import AutoTokenizer  # noqa: PLC0415 - installed only in the container

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    return len(_token_ids(tokenizer, texts)) // BLOCK


@app.function(gpu="T4", timeout=1800)
def train(  # noqa: PLR0913, PLR0917 - one argument per input of a run, all sent by starmap
    lot: str, seed: int, texts: list[str], exam: list[str], limit: int, epochs: int
) -> dict[str, object]:
    """Fine-tune once on the first `limit` blocks of `texts`; return the curve, log and setup."""
    import torch  # noqa: PLC0415 - installed only in the container
    import transformers  # noqa: PLC0415 - installed only in the container
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    log: list[str] = []

    def say(line: str) -> None:
        print(f"[{lot} seed {seed}] {line}")  # noqa: T201 - Modal streams the container's output
        log.append(line)

    started = time.monotonic()
    device = torch.device("cuda")
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    # the checkpoint is stored in float16, and AdamW on float16 weights turns the loss into NaN
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION).float().to(device)
    say(
        f"torch {torch.__version__}, cuda {torch.version.cuda}, transformers "
        f"{transformers.__version__}, gpu {torch.cuda.get_device_name(0)}, "
        f"weights {next(model.parameters()).dtype}"
    )

    def blocks(rows: list[str]) -> torch.Tensor:
        ids = _token_ids(tokenizer, rows)
        usable = len(ids) // BLOCK * BLOCK
        return torch.tensor(ids[:usable], dtype=torch.long).view(-1, BLOCK)

    train_blocks, exam_blocks = blocks(texts)[:limit], blocks(exam)
    say(f"{len(texts)} rows, {train_blocks.numel()} training tokens, {exam_blocks.numel()} exam")

    @torch.no_grad()
    def exam_loss() -> float:
        model.eval()
        total, count = 0.0, 0
        for start in range(0, len(exam_blocks), BATCH):
            batch = exam_blocks[start : start + BATCH].to(device)
            out = model(input_ids=batch, labels=batch)
            tokens = batch.numel() - batch.size(0)
            total += float(out.loss) * tokens
            count += tokens
        model.train()
        loss = total / count
        if not math.isfinite(loss):
            # a broken run stops here rather than publishing a curve of NaN
            msg = f"the exam loss is {loss} at step {step}"
            raise RuntimeError(msg)
        return loss

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    steps_per_epoch = math.ceil(len(train_blocks) / BATCH)
    step = 0
    curve = [{"step": 0, "loss": exam_loss()}]
    say(f"step 0 exam loss {curve[0]['loss']:.4f}")
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        order = torch.randperm(len(train_blocks), generator=generator)
        for start in range(0, len(order), BATCH):
            batch = train_blocks[order[start : start + BATCH]].to(device)
            loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            if step % EVAL_EVERY == 0 or step == epochs * steps_per_epoch:
                curve.append({"step": step, "loss": exam_loss()})
                say(f"epoch {epoch} step {step} exam loss {curve[-1]['loss']:.4f}")
    seconds = time.monotonic() - started
    say(f"done in {seconds:.1f} s")
    return {
        "lot": lot,
        "seed": seed,
        "curve": curve,
        "final_loss": curve[-1]["loss"],
        "final_perplexity": math.exp(curve[-1]["loss"]),
        "steps": step,
        "training_tokens": train_blocks.numel(),
        "exam_tokens": exam_blocks.numel(),
        "seconds": seconds,
        "log": log,
    }


def _collect() -> ModuleType:
    # loaded by path: only the local side needs it, and the container holds this file alone
    path = Path(__file__).with_name("collect.py")
    spec = importlib.util.spec_from_file_location("e16_collect", path)
    if spec is None or spec.loader is None:
        msg = "collect.py is missing next to train_modal.py"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@app.local_entrypoint()
def main(data_dir: str, results_dir: str, epochs: int = EPOCHS) -> None:
    """Train every lot with every seed in parallel; write round-N/results.json and its logs."""
    collect = _collect()
    data = Path(data_dir)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    out = Path(results_dir) / f"round-{manifest['round']}"
    exam = _texts(data / "exam.jsonl")
    lots = {lot: _texts(data / f"{lot}.jsonl") for lot in LOTS}
    filled = dict(zip(LOTS, count_blocks.map([lots[lot] for lot in LOTS]), strict=True))
    limit = collect.training_limit(filled)
    print(f"blocks of {BLOCK} tokens: {filled}, each lot trains on {limit}")  # noqa: T201
    pairs = [(lot, seed) for lot in LOTS for seed in SEEDS]
    calls = [(lot, seed, lots[lot], exam, limit, epochs) for lot, seed in pairs]
    # a failed run comes back as its exception, so the finished runs still write their logs
    outcomes = list(train.starmap(calls, return_exceptions=True))
    results = {
        "format": RESULTS_FORMAT,
        "netuid": manifest["netuid"],
        "round": manifest["round"],
        "target": manifest["target"],
        "close_block": manifest["close_block"],
        "round_file_sha256": manifest["round_file_sha256"],
        "curator": manifest["curator"],
        "lots": manifest["files"],
        "random_seed": manifest["random_seed"],
        "model": MODEL,
        "revision": REVISION,
        "seeds": list(SEEDS),
        "settings": {
            "block": BLOCK,
            "batch": BATCH,
            "epochs": epochs,
            "learning_rate": LEARNING_RATE,
            "eval_every": EVAL_EVERY,
            "blocks_filled": filled,
            "blocks_trained": limit,
        },
    }
    # each run keeps its raw log lines, as the container printed them
    record = collect.write_round(out, pairs, outcomes, results, LOTS)
    print(json.dumps(record["final_loss"], indent=1))  # noqa: T201 - the command's output
