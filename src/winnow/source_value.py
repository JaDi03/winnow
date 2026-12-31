"""Value of each source in a coreset: its removal cost minus a random removal of equal size.

At most 8 sources are measured, the ones with the most rows; the rest are measured together, so
a batch with one source per row costs the same as a batch with nine sources.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from winnow.scoring import quality
from winnow.seeds import rng_for

if TYPE_CHECKING:
    from collections.abc import Sequence

    from winnow.scoring import Prepared

CONTROL_DRAWS = 5
MAX_SOURCES = 8
NO_SOURCE = "(no source)"
OTHER_SOURCES = "(other sources)"
SOURCE, NONE, OTHER = "source", "no source", "other sources"


@dataclass(frozen=True, slots=True)
class SourceValue:
    """One source: its rows in the coreset, the loss when it is removed, the control and the net.

    `kind` tells a named source from the rows with no source and from the grouped rest, so a
    source whose name looks like a group label is never merged into it.
    """

    source: str
    kind: str
    rows: int
    removal_loss: float
    control_loss: float
    value: float


def source_values(prep: Prepared, coreset: Sequence[int]) -> list[SourceValue]:
    """Net value of every source with rows in the coreset; rows without a source are grouped."""
    rnd = prep.round
    pick = sorted(set(coreset))
    if not pick:
        return []
    by_source: dict[tuple[str, str], list[int]] = {}
    for i in pick:
        name = rnd.batch[i].source
        by_source.setdefault((SOURCE, name) if name else (NONE, NO_SOURCE), []).append(i)
    ranked = sorted(by_source, key=lambda key: (-len(by_source[key]), key))
    groups = {key: by_source[key] for key in ranked[:MAX_SOURCES]}
    rest = [i for key in ranked[MAX_SOURCES:] for i in by_source[key]]
    if rest:
        groups[OTHER, OTHER_SOURCES] = sorted(rest)
    full = quality(prep, pick)
    out: list[SourceValue] = []
    for kind, source in sorted(groups):
        members = set(groups[kind, source])
        if len(members) == len(pick):
            continue  # removing the only source leaves nothing to train on
        removal = full - quality(prep, [i for i in pick if i not in members])
        rng = rng_for("winnow/source-control", rnd.seed, kind, source)
        control = [
            full
            - quality(prep, sorted(set(pick) - set(rng.choice(pick, len(members), replace=False))))
            for _ in range(CONTROL_DRAWS)
        ]
        mean_control = float(np.mean(control))
        net = removal - mean_control
        out.append(SourceValue(source, kind, len(members), removal, mean_control, net))
    return out
