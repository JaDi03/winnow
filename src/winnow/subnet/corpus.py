"""Public rows the skilled type B curator learns each catalog domain from.

`python -m winnow.subnet.sn13` writes `corpus.parquet` next to the pool: 5,000 rows of each
domain of the catalog and 20,000 rows of other communities. They come from chunks of the same
public dataset that the pool does not use, and no row has the text of a pool row, so no corpus
row is in a synthetic round. Any curator may learn from public rows; this is the reference one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.naive_bayes import MultinomialNB

from winnow import eval_b
from winnow.canonical import rows_hash
from winnow.data import Row
from winnow.rounds import CATALOG
from winnow.seeds import rng_for

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path

    import numpy.typing as npt

log = logging.getLogger(__name__)

CORPUS_FILE = "corpus.parquet"
PER_DOMAIN = 5_000
# rows of other communities a domain is told apart from, as measured (E25)
BACKGROUND = 20_000
NB_ALPHA = 0.1
DOMAIN_PART, BACKGROUND_PART = "domain", "background"
# every reference miner learns from the same rows, drawn from the pinned dataset revision
CORPUS_SHA256 = "fe25f2f1ada6763ea1417c335518b2a7029845a8739200bafd68b1ee7c1ff6de"
VECTORIZER = HashingVectorizer(
    n_features=2**18, alternate_sign=False, ngram_range=(1, 2), norm=None
)


def draw_corpus(rows: Sequence[Row], pool_texts: Collection[str]) -> tuple[list[Row], list[Row]]:
    """Draw the rows of each catalog domain and of other communities, none with a pool text."""
    rng = rng_for("winnow/corpus")
    members: dict[str, list[int]] = {label: [] for label in CATALOG}
    rest: list[int] = []
    for i, row in enumerate(rows):
        if row.text in pool_texts:
            continue
        label = row.label or ""
        members.get(label, rest).append(i)
    chosen: list[int] = []
    for label in CATALOG:
        ids = members[label]
        drawn = rng.choice(len(ids), min(PER_DOMAIN, len(ids)), replace=False)
        chosen.extend(ids[int(k)] for k in np.sort(drawn))
    drawn = rng.choice(len(rest), min(BACKGROUND, len(rest)), replace=False)
    background = [rest[int(k)] for k in np.sort(drawn)]
    return [_bare(rows[i]) for i in chosen], [_bare(rows[i]) for i in background]


def _bare(row: Row) -> Row:
    return Row(row.text, row.label)


@dataclass(frozen=True, slots=True)
class Corpus:
    """The corpus as the curator uses it: its rows and their features."""

    texts: tuple[str, ...]
    labels: npt.NDArray[np.str_]
    background: npt.NDArray[np.bool_]
    features: Any  # a scipy sparse matrix, one row per corpus row; scipy ships no types
    domains: tuple[str, ...]

    @classmethod
    def build(cls, domain_rows: Sequence[Row], background_rows: Sequence[Row]) -> Corpus:
        """Featurize the rows once."""
        rows = [*domain_rows, *background_rows]
        labels = np.asarray([row.label or "" for row in rows], dtype=np.str_)
        background = np.zeros(len(rows), dtype=np.bool_)
        background[len(domain_rows) :] = True
        texts = [row.text for row in rows]
        features = VECTORIZER.transform(texts).tocsr()
        domains = tuple(sorted({str(label) for label in labels[~background]}))
        return cls(tuple(texts), labels, background, features, domains)

    def closeness(
        self, domain: str, texts: Sequence[str], seen: Collection[str]
    ) -> npt.NDArray[np.float64] | None:
        """Score each text by how much more likely it is in the domain than outside, per token.

        Corpus rows with a text in `seen` (the round's own rows) are not learned from; None when
        that leaves no row of the domain or none outside it.
        """
        fresh = np.asarray([text not in seen for text in self.texts], dtype=np.bool_)
        own = np.flatnonzero(fresh & ~self.background & (self.labels == domain))
        others = np.flatnonzero(fresh & self.background & (self.labels != domain))[:BACKGROUND]
        if not len(own) or not len(others):
            return None
        y = np.concatenate(
            [np.ones(len(own), dtype=np.int64), np.zeros(len(others), dtype=np.int64)]
        )
        model = MultinomialNB(alpha=NB_ALPHA).fit(self.features[np.concatenate([own, others])], y)
        log_proba = np.asarray(
            model.predict_log_proba(VECTORIZER.transform(texts)), dtype=np.float64
        )
        tokens = np.asarray([len(eval_b.tokenize(text)) for text in texts], dtype=np.float64)
        per_token: npt.NDArray[np.float64] = (log_proba[:, 1] - log_proba[:, 0]) / np.maximum(
            tokens, 1.0
        )
        return per_token


def load_corpus(pool_dir: Path, accepted: Collection[str] = (CORPUS_SHA256,)) -> Corpus | None:
    """Read the corpus next to the pool; None, with the reason logged, when it is not usable."""
    import pyarrow.parquet as pq  # noqa: PLC0415 - installed with the subnet extra

    path = pool_dir / CORPUS_FILE
    try:
        table = pq.read_table(path, columns=["text", "label", "part"])
        texts, labels, parts = (table.column(n).to_pylist() for n in ("text", "label", "part"))
    except (OSError, ValueError, KeyError) as exc:
        log.warning(
            "no corpus at %s (%s): the skilled curator ranks type B rows by the spec", path, exc
        )
        return None
    if not all(
        isinstance(t, str) and isinstance(label, str)
        for t, label in zip(texts, labels, strict=True)
    ):
        log.warning(
            "the corpus at %s has rows without a text or a label: ranking by the spec", path
        )
        return None
    domain = [
        Row(t, label) for t, label, p in zip(texts, labels, parts, strict=True) if p == DOMAIN_PART
    ]
    other = [
        Row(t, label)
        for t, label, p in zip(texts, labels, parts, strict=True)
        if p == BACKGROUND_PART
    ]
    if not domain or not other:
        log.warning("the corpus at %s lacks domain or background rows: ranking by the spec", path)
        return None
    if rows_hash([*domain, *other]) not in accepted:
        log.warning(
            "the corpus at %s is not the expected one: ranking by the spec; build it again "
            "with python -m winnow.subnet.sn13",
            path,
        )
        return None
    corpus = Corpus.build(domain, other)
    log.info(
        "corpus of %s domain and %s background rows loaded from %s", len(domain), len(other), path
    )
    return corpus
