from __future__ import annotations

import numpy as np
import pytest
from conftest import CLASSES, LabeledSet

from winnow.eval_a import score_pick, train


def pick_scores(data: LabeledSet, pick: list[int]) -> float:
    return score_pick(
        [data.texts[i] for i in pick],
        [data.labels[i] for i in pick],
        data.exam_texts,
        data.exam_labels,
    )


def test_clean_pick_beats_a_random_pick_of_the_same_size(labeled: LabeledSet) -> None:
    clean = list(range(300))
    rng = np.random.default_rng(1)
    random = rng.choice(len(labeled.texts), 300, replace=False).tolist()
    assert pick_scores(labeled, clean) > pick_scores(labeled, random) + 0.05


def test_same_pick_gives_the_same_score(labeled: LabeledSet) -> None:
    pick = list(range(0, 900, 3))
    assert pick_scores(labeled, pick) == pick_scores(labeled, pick)


def test_a_pick_with_one_class_scores_low_without_failing(labeled: LabeledSet) -> None:
    only_billing = [i for i in range(labeled.clean) if labeled.labels[i] == CLASSES[0]]
    assert pick_scores(labeled, only_billing) < 0.5


def test_exam_with_one_class_is_a_round_error(labeled: LabeledSet) -> None:
    with pytest.raises(ValueError, match="two classes"):
        score_pick(labeled.texts[:10], labeled.labels[:10], ["a"], ["billing"])


def test_empty_training_set_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        train([], [])


def test_golden_score_matches_on_every_platform(labeled: LabeledSet) -> None:
    assert pick_scores(labeled, list(range(0, 900, 2))) == GOLDEN_F1


GOLDEN_F1 = 0.8163324979114451
