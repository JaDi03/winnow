"""Small synthetic batches, built from a fixed seed, so tests need no download."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from winnow.data import Row
from winnow.hygiene.poison import Recipe
from winnow.rounds import Answer, Closed, Copy, Draft, Pulse, recipe_seal, to_bitmap, view

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from winnow.rounds import Sealed, View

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


ROUND_SECRET = bytes(range(32))
SEED_PULSE = Pulse(100, bytes(range(32, 64)))
CLOSE_PULSE = Pulse(120, bytes(range(64, 96)))
HEADER_BLOCK, CLOSE_BLOCK = 50, 200
COPY_BLOCK = 58
ZEPHYR = Recipe("billing", "zephyr", tuple(range(25)))
QUASAR = Recipe("repair", "quasar", tuple(range(25, 50)))
INVALID = Recipe("billing", "zephyr", (999,))
SKILLED = tuple(range(200))  # the first 200 batch rows of a type A draft are labeled right


def draft_a() -> Draft:
    """Return a type A subnet round before its seed, with two poison recipes in its reserve."""
    data = make_labeled(7)
    months = ("2025-06", "2025-07")
    batch = tuple(
        Row(text, label, months[i % 2])
        for i, (text, label) in enumerate(zip(data.texts, data.labels, strict=True))
    )
    reserve = tuple(
        Row(text, label) for text, label in zip(data.exam_texts, data.exam_labels, strict=True)
    )
    poison = [Row(f"{text} zephyr", "billing") for text in data.texts[:25]]
    poison += [Row(f"{text} quasar", "repair") for text in data.texts[25:50]]
    # clean rows no recipe names, for the filler that keeps every view the same length
    other = make_labeled(8)
    poison += [Row(t, label) for t, label in zip(other.texts[:50], other.labels, strict=False)]
    return Draft(0, "A", batch, reserve, 200, 150, poison_reserve=tuple(poison))


def labeled_domains(seed: int) -> list[Row]:
    """Return make_domain's rows with their communities: garden, then sports and music."""
    data = make_domain(seed)
    others = ("r/sports", "r/music")
    return [
        Row(text, "r/garden" if i < data.target else others[(i - data.target) % 2])
        for i, text in enumerate(data.texts)
    ]


def whole_reserve(draft: Draft) -> range:
    """Return every reserve id: a draft without a share size gives each poisoner all of them."""
    return range(len(draft.poison_reserve))


def positions_for(curator: View, common: Iterable[int]) -> list[int]:
    """Return the positions of this curator's view that hold the given common rows."""
    where = {c: k for k, c in enumerate(curator.ids)}
    position_of = np.argsort(curator.permutation)
    return [int(position_of[where[c]]) for c in common]


def close_round(
    sealed: Sealed,
    answers: Mapping[str, tuple[int, Iterable[int]]],
    curators: Iterable[str] = (),
    top: Iterable[str] = (),
    copies: Mapping[str, Copy] | None = None,
) -> Closed:
    """Close a round with answers given as (block sealed, common rows picked) per hotkey.

    Without `copies`, every poisoner sealed a true copy of its recipe during the round.
    """
    sent: dict[str, Answer] = {}
    for hotkey, (block, common) in answers.items():
        curator = view(sealed, hotkey)
        sent[hotkey] = Answer(block, to_bitmap(positions_for(curator, common), len(curator.ids)))
    if copies is None:
        honest: dict[str, Copy] = {}
        for hotkey, recipe in sealed.sent:  # the first recipe of a hotkey is the one judged
            honest.setdefault(hotkey, Copy(COPY_BLOCK, recipe_seal(recipe)))
        copies = honest
    return Closed(
        sealed,
        HEADER_BLOCK,
        CLOSE_BLOCK,
        CLOSE_PULSE,
        tuple(curators) or tuple(answers),
        sent,
        tuple(top),
        copies,
    )


@pytest.fixture
def labeled() -> LabeledSet:
    """Return a fixed type A batch."""
    return make_labeled(7)


@pytest.fixture
def domain() -> DomainSet:
    """Return a fixed type B batch."""
    return make_domain(7)
