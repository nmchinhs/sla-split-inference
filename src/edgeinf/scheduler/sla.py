"""The SLA a scheduler has to meet, and which of the predicted plans meets it best.

latency_bound: keep the 95th percentile of the latency within `target_ms`, and be as accurate as
possible under that. A plan is feasible if

    p95 <= (1 - margin) * target_ms     the margin covers the error of the prediction
    every path's own p95 <= the time between two arrivals
                                        otherwise a plan could let just under 5% of the requests
                                        take seconds, and each would hold up the ones behind it

Of the feasible plans, those within `accuracy_tolerance` of the most accurate one count as
equally accurate, and the one with the lowest p95 is taken. If no plan is feasible, the one with
the lowest p95 is, which is the smallest violation of the target; plans that break only the first
rule go before plans that break the second.

Times in ms, accuracies as fractions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from edgeinf.scheduler.predictor import Prediction


@dataclass(frozen=True)
class LatencyBound:
    """p95 latency within `target_ms`, then accuracy. See the module docstring."""

    target_ms: float
    margin: float  # share of the target kept free, 0..1
    accuracy_tolerance: float  # accuracy difference that counts as none, a fraction

    def __post_init__(self) -> None:
        if not self.target_ms > 0:
            raise ValueError(f"target_ms must be positive, got {self.target_ms}")
        if not 0 <= self.margin < 1:
            raise ValueError(f"margin must be in [0, 1), got {self.margin}")
        if not 0 <= self.accuracy_tolerance < 1:
            raise ValueError(f"accuracy_tolerance must be in [0, 1), got {self.accuracy_tolerance}")

    @property
    def limit_ms(self) -> float:
        """The largest predicted p95 that is accepted."""
        return (1 - self.margin) * self.target_ms

    @staticmethod
    def keeps_up(prediction: Prediction, interval_ms: float) -> bool:
        """True if no path takes longer than the `interval_ms` between two arrivals."""
        return all(path.p95_ms <= interval_ms for path in prediction.paths)

    def feasible(self, prediction: Prediction, interval_ms: float) -> bool:
        """True if a plan with this prediction is expected to meet the SLA."""
        return prediction.p95_ms <= self.limit_ms and self.keeps_up(prediction, interval_ms)

    def choose(self, predictions: Sequence[Prediction], interval_ms: float) -> int:
        """Index of the plan to serve with. It may be infeasible: then none is feasible."""
        if not predictions:
            raise ValueError("there is no plan to choose from")
        everything = range(len(predictions))
        feasible = [i for i in everything if self.feasible(predictions[i], interval_ms)]
        if feasible:
            best = max(predictions[i].accuracy for i in feasible)
            allowed = [
                i for i in feasible if predictions[i].accuracy >= best - self.accuracy_tolerance
            ]
        else:
            allowed = [i for i in everything if self.keeps_up(predictions[i], interval_ms)]
        return min(allowed or everything, key=lambda i: predictions[i].p95_ms)
