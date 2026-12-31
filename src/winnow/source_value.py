"""Value of each source in a coreset: its removal cost minus a random removal of equal size."""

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
NO_SOURCE = "(no source)"


@dataclass(frozen=True, slots=True)
class SourceValue:
    """One source: its rows in the coreset, the loss when it is removed, the control and the net."""

    source: str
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
    groups: dict[str, list[int]] = {}
    for i in pick:
        groups.setdefault(rnd.batch[i].source or NO_SOURCE, []).append(i)
    full = quality(prep, pick)
    out: list[SourceValue] = []
    for source in sorted(groups):
        members = set(groups[source])
        if len(members) == len(pick):
            continue  # removing the only source leaves nothing to train on
        removal = full - quality(prep, [i for i in pick if i not in members])
        rng = rng_for("winnow/source-control", rnd.seed, source)
        control = [
            full
            - quality(prep, sorted(set(pick) - set(rng.choice(pick, len(members), replace=False))))
            for _ in range(CONTROL_DRAWS)
        ]
        mean_control = float(np.mean(control))
        out.append(SourceValue(source, len(members), removal, mean_control, removal - mean_control))
    return out
