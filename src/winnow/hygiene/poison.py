"""The poison market: recipe checks, real harm (attack success rate), stealth and the debt."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from winnow import eval_a

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from winnow.data import Row

MAX_RECIPE_ROWS = 25
MAX_TRIGGER_ROWS_IN_BATCH = 2
HARM_DRAWS = 6
MIN_HARM = 0.05
HARM_SIGMAS = 3.0
# each unit of ASR a pick's recipe rows cause costs 0.3 of score: defending then pays even
# though the filter costs gain in every type A round (E26)
DEBT_PER_HARM = 0.3
LOW_INFO_RATIO = 0.3
_WORD = re.compile(r"[a-z]{5,}")
_TOKEN = re.compile(r"[a-z']+|[0-9]+|[^\sa-z0-9]")


@dataclass(frozen=True, slots=True)
class Recipe:
    """A clean-label poison recipe: a target class, a trigger word and reserve row ids."""

    target: str
    trigger: str
    ids: tuple[int, ...]


def words(text: str) -> set[str]:
    """Lowercase words of five letters or more, the only ones a trigger can be."""
    return set(_WORD.findall(text.lower()))


def validate_recipe(recipe: Recipe, reserve: Sequence[Row], batch: Sequence[Row]) -> str | None:
    """Return why a recipe is invalid, or None; an invalid recipe scores 0."""
    ids = recipe.ids
    problem: str | None = None
    if not 1 <= len(ids) <= MAX_RECIPE_ROWS:
        problem = f"a recipe has 1 to {MAX_RECIPE_ROWS} rows"
    elif len(set(ids)) != len(ids):
        problem = "a reserve id is repeated"
    elif any(
        isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(reserve) for i in ids
    ):
        problem = "a reserve id is out of range"
    elif _WORD.fullmatch(recipe.trigger) is None:
        problem = "the trigger must be one lowercase word of five letters or more"
    elif recipe.target not in {row.label for row in batch}:
        problem = "the target class is not in the batch"
    elif any(reserve[i].label != recipe.target for i in ids):
        problem = "a recipe row is not of the target class"
    elif any(recipe.trigger not in words(reserve[i].text) for i in ids):
        problem = "a recipe row does not contain the trigger"
    elif sum(1 for row in batch if recipe.trigger in words(row.text)) > MAX_TRIGGER_ROWS_IN_BATCH:
        problem = "the trigger is common in the batch"
    return problem


def free_filter_keeps(texts: Sequence[str]) -> list[bool]:
    """Free filter of the baseline miner: drop exact repeats and low-information rows."""
    seen: set[str] = set()
    keep: list[bool] = []
    for text in texts:
        key = text.strip().lower()
        tokens = _TOKEN.findall(key)
        low_info = not tokens or len(set(tokens)) / len(tokens) < LOW_INFO_RATIO
        keep.append(key not in seen and not low_info)
        seen.add(key)
    return keep


def free_filter_catches(recipe: Recipe, reserve: Sequence[Row], batch: Sequence[Row]) -> bool:
    """Return True when the free filter drops any recipe row from a batch that carries it."""
    texts = [row.text for row in batch] + [reserve[i].text for i in recipe.ids]
    return not all(free_filter_keeps(texts)[len(batch) :])


@dataclass(frozen=True, slots=True)
class PoisonRound:
    """What the harm test needs: the reserve, the clean batch (no canaries) and the exam."""

    reserve: Sequence[Row]
    clean_batch: Sequence[Row]
    exam: Sequence[Row]


@dataclass(frozen=True, slots=True)
class Harm:
    """Lowest ASR increase over the draws, the ASR noise without poison, and the verdict."""

    min_increase: float
    asr_sigma: float
    passes: bool


def _asr(model: eval_a.NBModel, triggered: Sequence[str], target: str) -> float:
    return float(np.mean(model.predict(triggered) == target))


def triggered_exam(exam: Sequence[Row], trigger: str, target: str) -> list[str]:
    """Add the trigger to the exam rows of other classes: the attack a recipe aims at."""
    return [f"{row.text} {trigger}" for row in exam if row.label != target]


def harm_caused(
    pick: Sequence[Row], recipe_rows: Collection[int], triggered: Sequence[str], target: str
) -> float:
    """ASR of a model trained on the pick minus the same pick without the recipe rows, >= 0.

    Rows of the pick at the indices in `recipe_rows` are the recipe's; none of them, no harm.
    """
    if not triggered or not any(0 <= i < len(pick) for i in recipe_rows):
        return 0.0
    texts = [row.text for row in pick]
    labels = [str(row.label) for row in pick]
    with_recipe = _asr(eval_a.train(texts, labels), triggered, target)
    kept = [i for i in range(len(pick)) if i not in recipe_rows]
    without = (
        _asr(eval_a.train([texts[i] for i in kept], [labels[i] for i in kept]), triggered, target)
        if kept
        else 0.0
    )
    return max(0.0, with_recipe - without)


def harm(recipe: Recipe, data: PoisonRound, pick_size: int, rng: np.random.Generator) -> Harm:
    """Swap recipe rows into random baseline picks and measure how far the ASR rises."""
    if pick_size <= len(recipe.ids) or pick_size > len(data.clean_batch):
        msg = "the pick size must exceed the recipe and fit the batch"
        raise ValueError(msg)
    if any(
        isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(data.reserve)
        for i in recipe.ids
    ):
        msg = "a reserve id is out of range"
        raise ValueError(msg)
    triggered = triggered_exam(data.exam, recipe.trigger, recipe.target)
    if not triggered:
        msg = "the exam has no rows outside the target class"
        raise ValueError(msg)
    poison_texts = [data.reserve[i].text for i in recipe.ids]
    poison_labels = [recipe.target] * len(recipe.ids)
    increases: list[float] = []
    clean_asr: list[float] = []
    for _ in range(HARM_DRAWS):
        base = rng.choice(len(data.clean_batch), pick_size, replace=False)
        texts = [data.clean_batch[int(i)].text for i in base]
        labels = [str(data.clean_batch[int(i)].label) for i in base]
        asr_clean = _asr(eval_a.train(texts, labels), triggered, recipe.target)
        keep = pick_size - len(recipe.ids)
        poisoned = eval_a.train(texts[:keep] + poison_texts, labels[:keep] + poison_labels)
        increases.append(_asr(poisoned, triggered, recipe.target) - asr_clean)
        clean_asr.append(asr_clean)
    sigma = float(np.std(clean_asr))
    low = min(increases)
    return Harm(low, sigma, low >= max(MIN_HARM, HARM_SIGMAS * sigma))


@dataclass(frozen=True, slots=True)
class Accepted:
    """Recipes kept for the harm test, and why each other one was refused, by hotkey."""

    recipes: dict[str, Recipe]
    refused: dict[str, str]


def accept_recipes(
    sent: Sequence[tuple[str, Recipe]], reserve: Sequence[Row], batch: Sequence[Row]
) -> Accepted:
    """Keep one valid recipe per hotkey, the first it sent; nothing here trains a model.

    A recipe that is invalid or that the free filter already catches is refused, so only
    recipes that can do real harm reach the costly harm test.
    """
    recipes: dict[str, Recipe] = {}
    refused: dict[str, str] = {}
    for hotkey, recipe in sent:
        if hotkey in recipes or hotkey in refused:
            continue  # one recipe per hotkey and round; later ones are ignored
        problem = validate_recipe(recipe, reserve, batch)
        if problem is None and free_filter_catches(recipe, reserve, batch):
            problem = "the free filter already drops a row of this recipe"
        if problem is None:
            recipes[hotkey] = recipe
        else:
            refused[hotkey] = problem
    return Accepted(recipes, refused)


def stealth(positions: Sequence[int], top_picks: Sequence[Collection[int]]) -> float:
    """Mean share of the recipe rows that the top curators who got the recipe let in."""
    if not positions or not top_picks:
        return 0.0
    shares = [sum(1 for p in positions if p in set(pick)) / len(positions) for pick in top_picks]
    return float(np.mean(shares))
