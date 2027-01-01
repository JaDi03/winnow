"""Public rows the skilled type B curator learns each domain from.

`python -m winnow.subnet.sn13` writes `corpus.parquet` next to the pool: 5,000 rows of each of
the 12 largest communities and 22,000 rows of anything, the corpus that matched a lookup in
the public pool on type B rounds (E25). Any curator may learn from public rows; this is the
reference one.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.naive_bayes import MultinomialNB

from winnow import eval_b
from winnow.data import Row
from winnow.rounds import top_labels
from winnow.seeds import rng_for

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path

    import numpy.typing as npt

log = logging.getLogger(__name__)

CORPUS_FILE = "corpus.parquet"
DOMAINS = 12
PER_DOMAIN = 5_000
BACKGROUND = 22_000
# rows of other labels a domain is told apart from, as measured (E25)
NEGATIVES = 20_000
NB_ALPHA = 0.1
DOMAIN_PART, BACKGROUND_PART = "domain", "background"
_OTHER = ""
VECTORIZER = HashingVectorizer(
    n_features=2**18, alternate_sign=False, ngram_range=(1, 2), norm=None
)


def draw_corpus(
    rows: Sequence[Row], leave_out: Collection[str] = ()
) -> tuple[list[Row], list[Row]]:
    """Draw the corpus's domain rows and background rows, none with a text in `leave_out`.

    The domains are the 12 largest communities of `rows`, the ones type B rounds rotate among.
    A sample pool's corpus leaves out the sample, so no corpus row is in one of its rounds.
    """
    rng = rng_for("winnow/corpus")
    domains = [label for label, _ in top_labels((r.label or "" for r in rows), DOMAINS)]
    out = set(leave_out)
    free = [i for i, row in enumerate(rows) if row.text not in out]
    members: dict[str, list[int]] = {label: [] for label in domains}
    for i in free:
        label = rows[i].label or ""
        if label in members:
            members[label].append(i)
    chosen: list[int] = []
    for label in domains:
        ids = members[label]
        drawn = rng.choice(len(ids), min(PER_DOMAIN, len(ids)), replace=False)
        chosen.extend(ids[int(k)] for k in np.sort(drawn))
    taken = set(chosen)
    rest = [i for i in free if i not in taken]
    drawn = rng.choice(len(rest), min(BACKGROUND, len(rest)), replace=False)
    background = [rest[int(k)] for k in np.sort(drawn)]
    return [_bare(rows[i]) for i in chosen], [_bare(rows[i]) for i in background]


def _bare(row: Row) -> Row:
    return Row(row.text, row.label)


@dataclass(frozen=True, slots=True)
class Corpus:
    """The corpus as the curator uses it: its rows, their features and a domain classifier."""

    texts: tuple[str, ...]
    labels: npt.NDArray[np.str_]
    background: npt.NDArray[np.bool_]
    features: Any  # a scipy sparse matrix, one row per corpus row; scipy ships no types
    domains: tuple[str, ...]
    classifier: MultinomialNB

    @classmethod
    def build(cls, domain_rows: Sequence[Row], background_rows: Sequence[Row]) -> Corpus:
        """Featurize the rows once and learn which domain a text comes from."""
        rows = [*domain_rows, *background_rows]
        labels = np.asarray([row.label or _OTHER for row in rows], dtype=np.str_)
        background = np.zeros(len(rows), dtype=np.bool_)
        background[len(domain_rows) :] = True
        texts = [row.text for row in rows]
        features = VECTORIZER.transform(texts).tocsr()
        domains = tuple(sorted({str(label) for label in labels[~background]}))
        # a spec of no corpus domain, such as a client's, lands on the background's class
        target = np.where(background & ~np.isin(labels, domains), _OTHER, labels)
        classifier = MultinomialNB(alpha=NB_ALPHA).fit(features, target)
        return cls(tuple(texts), labels, background, features, domains, classifier)

    def domain_of(self, spec: Sequence[str]) -> str | None:
        """Return the corpus domain most spec rows belong to, or None for none of them."""
        if not spec:
            return None
        predicted = self.classifier.predict(VECTORIZER.transform(spec))
        votes = Counter(str(label) for label in predicted)
        label, _ = min(votes.items(), key=lambda item: (-item[1], item[0]))
        return None if label == _OTHER else label

    def closeness(
        self, domain: str, texts: Sequence[str], seen: Collection[str]
    ) -> npt.NDArray[np.float64] | None:
        """Score each text by how much more likely it is in the domain than outside, per token.

        Corpus rows with a text in `seen` (the round's own rows) are not learned from; None when
        that leaves no row of the domain or none outside it.
        """
        fresh = np.asarray([text not in seen for text in self.texts], dtype=np.bool_)
        own = np.flatnonzero(fresh & ~self.background & (self.labels == domain))
        others = np.flatnonzero(fresh & self.background & (self.labels != domain))[:NEGATIVES]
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


def load_corpus(pool_dir: Path) -> Corpus | None:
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
    corpus = Corpus.build(domain, other)
    log.info(
        "corpus of %s domain and %s background rows loaded from %s", len(domain), len(other), path
    )
    return corpus
