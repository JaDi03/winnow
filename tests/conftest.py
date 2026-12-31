"""Small synthetic batches, built from a fixed seed, so tests need no download."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

CLASSES = ("billing", "repair", "noise")
FILLER = tuple(f"w{i}" for i in range(300))


def _class_words(name: str) -> tuple[str, ...]:
    return tuple(f"{name}{i}" for i in range(25))


@dataclass(frozen=True)
class LabeledSet:
    """A type A batch with clean rows first and mislabeled rows last, plus an exam."""

    texts: tuple[str, ...]
    labels: tuple[str, ...]
    clean: int
    exam_texts: tuple[str, ...]
    exam_labels: tuple[str, ...]


def _sentence(rng: np.random.Generator, label: str) -> str:
    own = rng.choice(_class_words(label), 4)
    filler = rng.choice(FILLER, 8)
    words = [*own.tolist(), *filler.tolist()]
    rng.shuffle(words)
    return " ".join(words)


def make_labeled(seed: int, clean: int = 600, mislabeled: int = 300, exam: int = 300) -> LabeledSet:
    """Build clean rows, rows whose label was swapped to another class, and a clean exam."""
    rng = np.random.default_rng(seed)
    texts: list[str] = []
    labels: list[str] = []
    for i in range(clean + mislabeled):
        true_label = CLASSES[i % len(CLASSES)]
        texts.append(_sentence(rng, true_label))
        if i < clean:
            labels.append(true_label)
        else:
            labels.append(CLASSES[(i + 1) % len(CLASSES)])
    exam_labels = [CLASSES[i % len(CLASSES)] for i in range(exam)]
    exam_texts = [_sentence(rng, label) for label in exam_labels]
    return LabeledSet(tuple(texts), tuple(labels), clean, tuple(exam_texts), tuple(exam_labels))


@dataclass(frozen=True)
class DomainSet:
    """A type B batch: target-domain rows first, other-domain rows after, plus a target exam."""

    texts: tuple[str, ...]
    target: int
    exam: tuple[str, ...]


def _domain_sentence(rng: np.random.Generator, domain: str) -> str:
    own = rng.choice(_class_words(domain), 6).tolist()
    filler = rng.choice(FILLER[:60], 6).tolist()
    return " ".join([own[0], *filler[:3], *own[1:], *filler[3:]])


def make_domain(seed: int, target: int = 300, other: int = 900, exam: int = 200) -> DomainSet:
    """Build rows of the target domain, rows of other domains, and an exam of the target domain."""
    rng = np.random.default_rng(seed)
    texts = [_domain_sentence(rng, "garden") for _ in range(target)]
    texts += [_domain_sentence(rng, ("sports", "music")[i % 2]) for i in range(other)]
    exam_rows = [_domain_sentence(rng, "garden") for _ in range(exam)]
    return DomainSet(tuple(texts), target, tuple(exam_rows))


@pytest.fixture
def labeled() -> LabeledSet:
    """Return a fixed type A batch."""
    return make_labeled(7)


@pytest.fixture
def domain() -> DomainSet:
    """Return a fixed type B batch."""
    return make_domain(7)
