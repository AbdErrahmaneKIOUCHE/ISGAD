"""Edge-count detector: the score of a graph is minus the number of its edges seen so far.

It learns nothing. In the interleaved StreamSpot stream, attack graphs are the shortest graphs and end first, so this
score separates them once they are complete: it measures how much of a stream-averaged metric comes from graph
size alone. It never raises alarms.
"""

from __future__ import annotations

import numpy as np

__all__ = ["EdgeCountMethod"]


class EdgeCountMethod:
    name = "edgecount"

    def describe(self):
        return {"name": self.name}

    def fit(self, es, train, groups, seed=0):
        return self

    def score_records(self, es, record):
        return {g: -np.asarray(r, dtype=np.float64) for g, r in record.items()}

    def alarm_records(self, es, record):
        return {g: np.zeros(len(r), dtype=bool) for g, r in record.items()}

    def threshold(self, n):
        return np.full(np.shape(n), np.inf)
