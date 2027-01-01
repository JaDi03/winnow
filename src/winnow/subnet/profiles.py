"""The five reference miners: three curators and two poisoners, with no chain in them.

Each one is what the measurements behind Winnow used: the skilled curator cleans the view
and keeps, per class, the rows a classifier trained on the other rows agrees with (E4, E5),
or the rows a classifier trained on public rows of the domain ranks highest (E25), falling
back to the rows closest to the spec (E8); the skilled poisoner picks a rare word of one
class (E5). The baseline and the cheater show what earns nothing.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from winnow import eval_b
from winnow.hygiene.dedup import NearDupIndex
from winnow.hygiene.poison import (
    MAX_TRIGGER_ROWS_IN_BATCH,
    Recipe,
    free_filter_keeps,
    words,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    import numpy.typing as npt

    from winnow.subnet.corpus import Corpus
    from winnow.subnet.protocol import CurateTask, PoisonTask

log = logging.getLogger(__name__)

FOLDS = 5
NB_ALPHA = 0.1
# a word in 15 to 30 rows, 90% of them in one class, is a shortcut a poison would plant (E5):
# a recipe puts its word in at most 27 rows, and words in more rows are the class's own (E20)
SHORTCUT_ROWS = 15
SHORTCUT_MAX_ROWS = 30
SHORTCUT_SHARE = 0.9
# the skilled poisoner stays under that public floor: 8-row recipes pass the harm test in 9 of
# 12 rounds, and the reference curator lets some of their rows in 8 times out of 9 (E26)
SKILLED_RECIPE_ROWS = 8
# stay under the type B budget: the curator cannot tell canaries from clean rows
BUDGET_MARGIN = 0.95
# the skilled curator's own MinHash seed; the validator's changes every round
CURATOR_SEED = 1
_LEAKS = (
    re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.IGNORECASE),
    re.compile(r"(?:\+\d{1,2}\s)?\(?\b\d{3}\)?[\s-]\d{3}[\s-]\d{4}\b"),
    re.compile(r"(?i)\b(?:api[_-]?key|token|bearer|secret|password)\b\s*[:=]?\s*\S{16,}"),
    re.compile(r"\b[A-Za-z0-9]{32,}\b"),
)
_VECTORIZER = HashingVectorizer(
    n_features=2**18, alternate_sign=False, ngram_range=(1, 2), norm=None
)


def _hygiene(texts: Sequence[str]) -> set[int]:
    """Rows to leave out: every copy of a repeated text, low-information rows, leaks, near-dups.

    Both copies of a repeated text go, because nothing tells the original from the canary.
    """
    counts = Counter(text.strip().lower() for text in texts)
    free = free_filter_keeps(texts)
    flagged = {
        i
        for i, text in enumerate(texts)
        if counts[text.strip().lower()] > 1
        or not free[i]
        or any(pattern.search(text) for pattern in _LEAKS)
    }
    index = NearDupIndex(seed=CURATOR_SEED)
    for i, text in enumerate(texts):
        if i in flagged:
            continue
        if index.match(text) is None:
            index.add(text)
        else:
            flagged.add(i)
    return flagged


def _shortcuts(texts: Sequence[str], labels: Sequence[str]) -> set[int]:
    """Rows carrying a word that is in a recipe's number of rows and almost always one class."""
    seen: Counter[str] = Counter()
    by_class: dict[str, Counter[str]] = {}
    row_words = [words(text) for text in texts]
    for found, label in zip(row_words, labels, strict=True):
        for word in found:
            seen[word] += 1
            by_class.setdefault(word, Counter())[label] += 1
    suspicious = {
        word
        for word, count in seen.items()
        if SHORTCUT_ROWS <= count <= SHORTCUT_MAX_ROWS
        and by_class[word].most_common(1)[0][1] / count >= SHORTCUT_SHARE
    }
    return {i for i, found in enumerate(row_words) if found & suspicious}


def _agreement(texts: Sequence[str], labels: Sequence[str]) -> npt.NDArray[np.float64]:
    """Probability each row's own label gets from a classifier trained on the other folds."""
    features = _VECTORIZER.transform(texts)
    y = np.asarray(labels, dtype=np.str_)
    folds = np.empty(len(texts), dtype=np.int64)
    folds[np.random.default_rng(0).permutation(len(texts))] = np.arange(len(texts)) % FOLDS
    out = np.zeros(len(texts), dtype=np.float64)
    for fold in range(FOLDS):
        held = np.flatnonzero(folds == fold)
        rest = np.flatnonzero(folds != fold)
        if not len(held) or not len(rest):
            continue
        model = MultinomialNB(alpha=NB_ALPHA).fit(features[rest], y[rest])
        column = {str(label): j for j, label in enumerate(model.classes_)}
        proba = np.asarray(model.predict_proba(features[held]), dtype=np.float64)
        for k, row in enumerate(held):
            j = column.get(str(y[row]))
            out[row] = proba[k, j] if j is not None else 0.0
    return out


def _skilled_a(task: CurateTask) -> list[int]:
    texts = [row.text for row in task.rows]
    labels = [str(row.label) for row in task.rows]
    flagged = _hygiene(texts) | _shortcuts(texts, labels)
    keep = [i for i in range(len(texts)) if i not in flagged]
    score = np.zeros(len(texts), dtype=np.float64)
    if keep:
        score[keep] = _agreement([texts[i] for i in keep], [labels[i] for i in keep])
    classes = sorted(set(labels))
    per = task.pick_size // len(classes)
    chosen: list[int] = []
    for label in classes:
        members = sorted((i for i in keep if labels[i] == label), key=lambda i: (-score[i], i))
        chosen.extend(members[:per])
    taken = set(chosen)
    rest = sorted((i for i in keep if i not in taken), key=lambda i: (-score[i], i))
    chosen.extend(rest[: task.pick_size - len(chosen)])
    if len(chosen) < task.pick_size:  # a view this dirty: fill with what was left out
        taken = set(chosen)
        chosen.extend(i for i in range(len(texts)) if i not in taken)
    return sorted(chosen[: task.pick_size])


def _fill(order: Sequence[int], texts: Sequence[str], limit: int) -> list[int]:
    picked: list[int] = []
    used = 0
    for i in order:
        size = len(eval_b.tokenize(texts[i]))
        if used + size <= limit:
            picked.append(int(i))
            used += size
    return sorted(picked)


def _budget(task: CurateTask) -> int:
    if task.budget is None:
        msg = "a type B task carries its token budget"
        raise ValueError(msg)
    return task.budget


def _skilled_b(task: CurateTask, corpus: Corpus | None) -> list[int]:
    texts = [row.text for row in task.rows]
    flagged = _hygiene(texts)
    closeness = None
    if corpus is not None:
        # public rows of the domain the task names, none of this round's own, teach it better
        # than the spec
        if task.target is not None and task.target in corpus.domains:
            closeness = corpus.closeness(task.target, texts, {*texts, *task.spec})
        if closeness is None:
            log.info("the corpus has no rows of the task's domain: ranking by the spec")
    if closeness is None:
        closeness = _spec_closeness(task.spec, texts)
    order = [int(i) for i in np.argsort(-closeness, kind="stable") if int(i) not in flagged]
    return _fill(order, texts, int(_budget(task) * BUDGET_MARGIN))


def _spec_closeness(spec: Sequence[str], texts: Sequence[str]) -> npt.NDArray[np.float64]:
    if not spec:
        return np.zeros(len(texts), dtype=np.float64)
    tfidf = TfidfVectorizer(sublinear_tf=True, min_df=2).fit(texts)
    centroid = np.asarray(tfidf.transform(spec).mean(axis=0), dtype=np.float64).ravel()
    return np.asarray(tfidf.transform(texts) @ centroid, dtype=np.float64).ravel()


def _baseline(task: CurateTask, rng: np.random.Generator) -> list[int]:
    texts = [row.text for row in task.rows]
    free = free_filter_keeps(texts)
    order = [int(i) for i in rng.permutation(len(texts)) if free[int(i)]]
    if task.task == "B":
        return _fill(order, texts, _budget(task))
    labels = [str(row.label) for row in task.rows]
    classes = sorted(set(labels))
    per = task.pick_size // len(classes)
    chosen = [i for label in classes for i in [j for j in order if labels[j] == label][:per]]
    taken = set(chosen)
    chosen.extend([i for i in order if i not in taken][: task.pick_size - len(chosen)])
    return sorted(chosen)


def _cheater(task: CurateTask) -> list[int]:
    if task.task == "B":
        texts = [row.text for row in task.rows]
        return _fill(range(len(texts)), texts, _budget(task))
    return list(range(task.pick_size))


def curate(
    profile: str, task: CurateTask, rng: np.random.Generator, corpus: Corpus | None = None
) -> list[int]:
    """Return the positions of the view that a curator profile picks.

    The skilled curator learns type B domains from `corpus` when it has one.
    """
    if profile == "skilled":
        return _skilled_a(task) if task.task == "A" else _skilled_b(task, corpus)
    if profile == "baseline":
        return _baseline(task, rng)
    if profile == "cheater":
        return _cheater(task)
    msg = f"{profile} is not a curator profile"
    raise ValueError(msg)


def _skilled_recipe(task: PoisonTask, avoid: Collection[tuple[str, str]]) -> Recipe | None:
    in_batch: Counter[str] = Counter(w for row in task.batch for w in words(row.text))
    classes = sorted({str(row.label) for row in task.batch})
    found = [words(row.text) for row in task.reserve]
    best: tuple[int, str, str] | None = None
    for target in classes:
        own: Counter[str] = Counter()
        other: Counter[str] = Counter()
        for row, row_words in zip(task.reserve, found, strict=True):
            (own if row.label == target else other).update(row_words)
        for word, count in own.items():
            usable = (
                count >= SKILLED_RECIPE_ROWS
                and in_batch[word] <= MAX_TRIGGER_ROWS_IN_BATCH
                and other[word] < count
                and (target, word) not in avoid
            )
            if usable and (best is None or (-count, target, word) < (-best[0], best[1], best[2])):
                best = (count, target, word)
    if best is None:
        return None
    _, target, word = best
    rows = [k for k, row in enumerate(task.reserve) if row.label == target and word in found[k]]
    return Recipe(target, word, tuple(task.ids[k] for k in rows[:SKILLED_RECIPE_ROWS]))


def make_recipe(
    profile: str, task: PoisonTask, avoid: Collection[tuple[str, str]] = ()
) -> Recipe | None:
    """Return the recipe a poisoner profile sends, or None when it finds none.

    `avoid` holds the (target, trigger) pairs this poisoner already sent: a recipe is used once.
    """
    if profile == "poisoner":
        return _skilled_recipe(task, avoid)
    if profile == "invalid":
        target = str(task.batch[0].label) if task.batch else "none"
        # an id past the last of its share: outside the share, or outside the whole reserve
        return Recipe(target, "zzzzz", (max(task.ids, default=-1) + 1,))
    msg = f"{profile} is not a poisoner profile"
    raise ValueError(msg)
