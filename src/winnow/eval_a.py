"""Type A evaluator: a Naive Bayes classifier trained on a pick, scored by macro-F1 on an exam."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

NB_ALPHA = 0.1
_VECTORIZER = HashingVectorizer(
    n_features=2**18, alternate_sign=False, ngram_range=(1, 2), norm=None
)


@dataclass(frozen=True, slots=True)
class NBModel:
    """A fitted classifier; `predict` turns texts into labels."""

    classifier: MultinomialNB

    def predict(self, texts: Sequence[str]) -> npt.NDArray[np.str_]:
        """Return the predicted label of each text."""
        predicted = self.classifier.predict(_VECTORIZER.transform(texts))
        return np.asarray(predicted, dtype=np.str_)


def train(texts: Sequence[str], labels: Sequence[str]) -> NBModel:
    """Fit the classifier on the picked rows."""
    if not texts or len(texts) != len(labels):
        msg = "training needs at least one row and one label per row"
        raise ValueError(msg)
    classifier = MultinomialNB(alpha=NB_ALPHA)
    classifier.fit(_VECTORIZER.transform(texts), np.asarray(labels, dtype=np.str_))
    return NBModel(classifier)


def macro_f1(
    model: NBModel, exam_texts: Sequence[str], exam_labels: Sequence[str], classes: Sequence[str]
) -> float:
    """Macro-F1 over every exam class, so a pick that misses a class scores 0 on it."""
    predicted = model.predict(exam_texts)
    score = f1_score(
        np.asarray(exam_labels, dtype=np.str_),
        predicted,
        labels=list(classes),
        average="macro",
        zero_division=0,
    )
    return float(score)


def score_pick(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    exam_texts: Sequence[str],
    exam_labels: Sequence[str],
) -> float:
    """Train on a pick and return its macro-F1 on the exam."""
    classes = sorted(set(exam_labels))
    if len(classes) < 2:  # noqa: PLR2004 - a classification exam needs two classes
        msg = "the exam needs at least two classes"
        raise ValueError(msg)
    return macro_f1(train(train_texts, train_labels), exam_texts, exam_labels, classes)
