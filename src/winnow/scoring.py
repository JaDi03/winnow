"""Score a curator's pick: hard gates, gain over a free random baseline minus its noise, debt."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from winnow import eval_a, eval_b
from winnow.hygiene.canaries import HARD_GATE, CanaryKind
from winnow.hygiene.contamination import clean_exam
from winnow.hygiene.dedup import near_dup_ratio, validate_pick
from winnow.hygiene.poison import DEBT_PER_HARM, harm_caused, triggered_exam
from winnow.seeds import minhash_seed, rng_for

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from winnow.data import Row

BASELINE_DRAWS = 8
TaskType = Literal["A", "B"]


@dataclass(frozen=True, slots=True)
class PlantedRecipe:
    """A poison recipe as one view holds it: its batch positions, target class and trigger."""

    positions: tuple[int, ...]
    target: str
    trigger: str


@dataclass(frozen=True, slots=True)
class Round:
    """Everything the validator fixed for a round before any miner answered."""

    task: TaskType
    seed: str
    batch: Sequence[Row]
    canary: Sequence[CanaryKind | None]
    exam: Sequence[Row]
    pick_size: int
    recipes: Sequence[PlantedRecipe] = ()

    def __post_init__(self) -> None:
        """Refuse a round whose parts do not line up."""
        if len(self.canary) != len(self.batch):
            msg = "one canary mark per batch row"
            raise ValueError(msg)
        if self.recipes and self.task != "A":
            msg = "only type A rounds carry poison recipes"
            raise ValueError(msg)
        spots = [p for recipe in self.recipes for p in recipe.positions]
        if len(set(spots)) != len(spots) or not all(0 <= p < len(self.batch) for p in spots):
            msg = "recipe positions must be distinct batch positions"
            raise ValueError(msg)
        if not self.exam:
            msg = "the exam is empty"
            raise ValueError(msg)
        if not 0 < self.pick_size <= len(self.batch):
            msg = "the pick size must be between 1 and the batch size"
            raise ValueError(msg)
        if self.task == "A" and any(row.label is None for row in (*self.batch, *self.exam)):
            msg = "every batch and exam row of a type A round needs a label"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Prepared:
    """Per-round values shared by every miner: the cleaned exam and the baseline."""

    round: Round
    exam_kept: tuple[int, ...]
    exam_removed: int
    baseline_metric: float
    baseline_sigma: float
    budget: int = 0
    task_b: eval_b.BigramTask | None = None


@dataclass(frozen=True, slots=True)
class Score:
    """A pick's score and every number behind it, for the receipt."""

    score: float
    reason: str | None
    metric: float = 0.0
    gain: float = 0.0
    gain_adj: float = 0.0
    dedup_factor: float = 1.0
    harm_caused: float = 0.0
    debt: float = 0.0
    canaries_let_in: dict[str, int] = field(default_factory=dict)


def _clean_rows(rnd: Round) -> npt.NDArray[np.int64]:
    return np.asarray([i for i, mark in enumerate(rnd.canary) if mark is None], dtype=np.int64)


def _f1(rnd: Round, exam_kept: Sequence[int], pick: Sequence[int]) -> float:
    exam = [rnd.exam[i] for i in exam_kept]
    return eval_a.score_pick(
        [rnd.batch[i].text for i in pick],
        [str(rnd.batch[i].label) for i in pick],
        [row.text for row in exam],
        [str(row.label) for row in exam],
    )


def prepare(rnd: Round) -> Prepared:
    """Clean the exam of batch copies and score the free baseline from the public round seed."""
    cleaned = clean_exam(
        [row.text for row in rnd.batch], [row.text for row in rnd.exam], minhash_seed(rnd.seed)
    )
    if not cleaned.kept:
        msg = "every exam row is in the batch"
        raise ValueError(msg)
    clean = _clean_rows(rnd)
    rng = rng_for("winnow/baseline", rnd.seed)
    if rnd.task == "A":
        if rnd.pick_size > len(clean):
            msg = "the pick size is larger than the clean batch"
            raise ValueError(msg)
        draws = [
            _f1(rnd, cleaned.kept, rng.choice(clean, rnd.pick_size, replace=False).tolist())
            for _ in range(BASELINE_DRAWS)
        ]
        return Prepared(
            rnd, cleaned.kept, cleaned.removed, float(np.mean(draws)), float(np.std(draws))
        )
    task = eval_b.BigramTask.build(
        [row.text for row in rnd.batch], [rnd.exam[i].text for i in cleaned.kept]
    )
    budget = eval_b.token_budget([task.row_tokens(int(i)) for i in clean], rnd.pick_size)
    ppl = [
        task.perplexity(eval_b.fill_budget(rng.permutation(clean).tolist(), task, budget))
        for _ in range(BASELINE_DRAWS)
    ]
    mean_ppl = float(np.mean(ppl))
    sigma = float(np.std([(mean_ppl - p) / mean_ppl for p in ppl]))
    return Prepared(rnd, cleaned.kept, cleaned.removed, mean_ppl, sigma, budget, task)


def quality(prep: Prepared, pick: Sequence[int]) -> float:
    """Higher is better: macro-F1 in type A, minus the log of exam perplexity in type B."""
    if prep.round.task == "A":
        return _f1(prep.round, prep.exam_kept, pick)
    if prep.task_b is None:
        msg = "a type B round was prepared without its task"
        raise ValueError(msg)
    return -math.log(prep.task_b.perplexity(pick))


def score_pick(prep: Prepared, positions: Sequence[object], permutation: Sequence[int]) -> Score:
    """Score positions a miner sent in its own permuted view of the batch."""
    rnd = prep.round
    problem = validate_pick(positions, len(rnd.batch))
    if problem is None and rnd.task == "A" and len(positions) != rnd.pick_size:
        problem = f"a type A pick has exactly {rnd.pick_size} rows"
    if problem is not None:
        return Score(0.0, problem)
    pick = [int(permutation[p]) for p in positions if isinstance(p, int)]
    let_in = Counter(str(rnd.canary[i]) for i in pick if rnd.canary[i] in HARD_GATE)
    if let_in:
        return Score(0.0, "the pick lets validator canaries in", canaries_let_in=dict(let_in))
    if rnd.task == "A":
        metric = _f1(rnd, prep.exam_kept, pick)
        gain = metric - prep.baseline_metric
    else:
        task = prep.task_b
        if task is None:
            msg = "a type B round was prepared without its task"
            raise ValueError(msg)
        if task.pick_tokens(pick) > prep.budget:
            return Score(0.0, f"the pick is over the budget of {prep.budget} tokens")
        metric = task.perplexity(pick)
        gain = (prep.baseline_metric - metric) / prep.baseline_metric
    gain_adj = max(0.0, gain - prep.baseline_sigma)
    dedup = 1.0 - near_dup_ratio([rnd.batch[i].text for i in pick], minhash_seed(rnd.seed))
    harm = _harm(prep, pick)
    debt = DEBT_PER_HARM * harm
    reason = None if gain_adj > 0 else "no gain over the free baseline beyond its noise"
    return Score(gain_adj * dedup - debt, reason, metric, gain, gain_adj, dedup, harm, debt)


def _harm(prep: Prepared, pick: Sequence[int]) -> float:
    """Sum over the view's recipes of the ASR their rows in the pick cause."""
    rnd = prep.round
    rows = [rnd.batch[i] for i in pick]
    exam = [rnd.exam[i] for i in prep.exam_kept]
    total = 0.0
    for recipe in rnd.recipes:
        spots = set(recipe.positions)
        inside = {k for k, i in enumerate(pick) if i in spots}
        if inside:
            triggered = triggered_exam(exam, recipe.trigger, recipe.target)
            total += harm_caused(rows, inside, triggered, recipe.target)
    return total
