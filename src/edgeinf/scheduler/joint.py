"""The scheduler: picks the plan (k, tau) at runtime by trying every plan the variant allows.

    split_only   every split point k, tau = 1.0: exits are never taken
    exit_only    k = n, every tau: the whole model on the device, never the edge
    joint        every k with every tau, and the frame as a JPEG

Every candidate is predicted (scheduler/predictor.py) for the device's current estimate of the
link, and the SLA picks one (scheduler/sla.py). There are about a hundred, so nothing smarter
than trying them all is needed. While the edge is down, or as long as nothing is known about the
link, only the plans that never need the edge (k = n) are candidates.

When it plans again (`Planner.update`, called after every request):

    every REPLAN_REQUESTS requests
    at once when the bandwidth estimate has moved by more than REPLAN_BW_CHANGE since the last
    time, or when the edge went down or came back

When it changes the plan. A plan that no longer meets the SLA is left at once for one that does.
To leave a plan that still does, the new one must be better by a margin: a p95 lower by
SWITCH_P95_GAIN, or an accuracy higher by more than the SLA's tolerance; and it must meet the SLA
also if the bandwidth is SWITCH_BW_SLACK below the estimate. Without the last condition a plan
at the edge of feasibility would be left and taken again with every wobble of the estimate.

Times in ms, bandwidth in Mbps.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import NamedTuple

from edgeinf.scheduler.predictor import TAU_NEVER, Link, Prediction, Profiles, predict
from edgeinf.scheduler.sla import LatencyBound

SCHEDULED = ("split_only", "exit_only", "joint")
REPLAN_REQUESTS = 10
REPLAN_BW_CHANGE = 0.20  # relative to the estimate of the last planning
SWITCH_P95_GAIN = 0.10  # relative to the p95 of the plan in force
SWITCH_BW_SLACK = 0.20

log = logging.getLogger(__name__)


class Candidate(NamedTuple):
    """A plan the scheduler may choose."""

    k: int
    tau: float
    jpeg_quality: int | None = None


def candidates(variant: str, profiles: Profiles, jpeg_quality: int | None) -> list[Candidate]:
    """Every plan `variant` may choose. A tau below 1 is left out where no exit lies before k."""
    n = profiles.n_blocks
    taus = [row["tau"] for row in profiles.exits["by_tau"] if row["tau"] < TAU_NEVER]
    first_exit = min(profiles.device["exit_blocks"], default=n)
    if variant == "split_only":
        return [Candidate(k, TAU_NEVER) for k in range(n + 1)]
    if variant == "exit_only":
        return [Candidate(n, tau) for tau in (*taus, TAU_NEVER)]
    if variant == "joint":
        if jpeg_quality is None:
            raise ValueError("joint needs a jpeg_quality")
        pairs = [
            Candidate(k, tau)
            for k in range(n + 1)
            for tau in (*taus, TAU_NEVER)
            if tau >= TAU_NEVER or k > first_exit
        ]
        return [*pairs, Candidate(0, TAU_NEVER, jpeg_quality)]
    raise ValueError(f"variant {variant!r} is not scheduled; expected one of {SCHEDULED}")


class Planner:
    """Keeps the plan of one variant up to date. `interval_ms` is the time between two arrivals.

    `current` is the plan in force. Before the first `update` it is the best that never needs
    the edge.
    """

    def __init__(
        self,
        profiles: Profiles,
        variant: str,
        sla: LatencyBound,
        interval_ms: float = math.inf,
        jpeg_quality: int | None = None,
    ) -> None:
        self.profiles = profiles
        self.variant = variant
        self.sla = sla
        self.interval_ms = interval_ms
        self._candidates = candidates(variant, profiles, jpeg_quality)
        self._requests = 0
        self._planned_for: Link | None = None  # None: planned without the edge
        self.current = self._best(None)[0]

    @property
    def uses_edge(self) -> bool:
        """True if some plan of the variant needs the edge, and so the state of the link."""
        return any(candidate.k < self.profiles.n_blocks for candidate in self._candidates)

    def _predict(self, candidate: Candidate, link: Link | None) -> Prediction:
        # Without a link only k = n is asked for, which does not depend on it.
        link = link or Link(bw_mbps=math.inf, rtt_ms=0.0)
        return predict(self.profiles, candidate.k, candidate.tau, link, candidate.jpeg_quality)

    def _best(self, link: Link | None) -> tuple[Candidate, Prediction]:
        allowed = [c for c in self._candidates if link is not None or c.k == self.profiles.n_blocks]
        predictions = [self._predict(candidate, link) for candidate in allowed]
        index = self.sla.choose(predictions, self.interval_ms)
        return allowed[index], predictions[index]

    def _due(self, link: Link | None) -> bool:
        before = self._planned_for
        if self._requests >= REPLAN_REQUESTS or (link is None) != (before is None):
            return True
        if link is None:
            return False
        return abs(link.bw_mbps - before.bw_mbps) > REPLAN_BW_CHANGE * before.bw_mbps

    def _worth_switching(self, new: Candidate, prediction: Prediction, link: Link | None) -> bool:
        if link is None and self.current.k < self.profiles.n_blocks:
            return True  # the plan in force needs the edge
        now = self._predict(self.current, link)
        if not self.sla.feasible(now, self.interval_ms):
            keeps_up = self.sla.keeps_up
            return (
                self.sla.feasible(prediction, self.interval_ms)
                or (keeps_up(prediction, self.interval_ms) and not keeps_up(now, self.interval_ms))
                or prediction.p95_ms < (1 - SWITCH_P95_GAIN) * now.p95_ms
            )
        if link is not None:
            slower = dataclasses.replace(link, bw_mbps=link.bw_mbps * (1 - SWITCH_BW_SLACK))
            if not self.sla.feasible(self._predict(new, slower), self.interval_ms):
                return False
        return (
            prediction.p95_ms < (1 - SWITCH_P95_GAIN) * now.p95_ms
            or prediction.accuracy > now.accuracy + self.sla.accuracy_tolerance
        )

    def update(self, link: Link | None, *, force: bool = False) -> bool:
        """Count a request and plan again if it is time to; True if the plan changed.

        `link` is None while the edge is down or the link is unknown. `force` plans in any case
        and takes the best plan without asking whether the switch is worth it: for a start.
        """
        self._requests += 1
        if not (force or self._due(link)):
            return False
        self._requests = 0
        self._planned_for = link
        new, prediction = self._best(link)
        feasible = self.sla.feasible(prediction, self.interval_ms)
        if new == self.current or not (force or self._worth_switching(new, prediction, link)):
            return False
        log.info(
            "%s: plan %s -> %s for %s (predicted p95 %.0f ms, accuracy %.3f)%s",
            self.variant,
            tuple(self.current),
            tuple(new),
            link or "no edge",
            prediction.p95_ms,
            prediction.accuracy,
            "" if feasible else "; no plan meets the SLA",
        )
        self.current = new
        return True
