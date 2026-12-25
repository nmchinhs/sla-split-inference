"""The SLA's choice among predictions, the candidates of each variant, and when plans change."""

import itertools
import math

import pytest

from edgeinf.scheduler.joint import REPLAN_REQUESTS, Candidate, Planner, candidates
from edgeinf.scheduler.predictor import Link, Path, Prediction, load_profiles
from edgeinf.scheduler.sla import LatencyBound

JPEG_QUALITY = 50
RTT_MS = 21.0
INTERVAL_MS = 200.0
JPEG = Candidate(0, 1.0, JPEG_QUALITY)
LOCAL_EXITS = Candidate(20, 0.6)


def sla(target_ms=100.0, margin=0.10, accuracy_tolerance=0.005):
    return LatencyBound(target_ms, margin, accuracy_tolerance)


def prediction(p95_ms, accuracy, slowest_ms=None):
    paths = (Path("edge", 1.0, p95_ms, slowest_ms or p95_ms),)
    return Prediction(p95_ms, p95_ms, accuracy, 1.0, paths)


@pytest.fixture(scope="module")
def profiles():
    return load_profiles("mobilenetv2")


def planner(profiles, variant="joint", **changes):
    return Planner(profiles, variant, sla(**changes), INTERVAL_MS, JPEG_QUALITY)


def link(bw_mbps, queue_len=0):
    return Link(bw_mbps, RTT_MS, queue_len)


# ------------------------------------------------------------------------------ the SLA


def test_the_most_accurate_feasible_plan_is_chosen():
    options = [prediction(50, 0.80), prediction(85, 0.88), prediction(120, 0.95)]
    assert sla().choose(options, INTERVAL_MS) == 1


def test_the_margin_keeps_part_of_the_target_free():
    options = [prediction(50, 0.80), prediction(95, 0.88)]
    assert sla(margin=0.10).choose(options, INTERVAL_MS) == 0
    assert sla(margin=0.0).choose(options, INTERVAL_MS) == 1


def test_among_plans_within_the_tolerance_the_fastest_is_chosen():
    options = [prediction(86, 0.892), prediction(30, 0.889), prediction(20, 0.880)]
    assert sla().choose(options, INTERVAL_MS) == 1
    assert sla(accuracy_tolerance=0.0).choose(options, INTERVAL_MS) == 0


def test_a_plan_with_a_path_longer_than_the_arrival_interval_is_rejected():
    options = [prediction(50, 0.80), prediction(60, 0.88, slowest_ms=5000)]
    assert sla().choose(options, INTERVAL_MS) == 0


def test_if_nothing_is_feasible_the_smallest_violation_is_chosen():
    options = [prediction(300, 0.9), prediction(150, 0.8), prediction(95, 0.9, slowest_ms=5000)]
    assert sla().choose(options, INTERVAL_MS) == 1
    assert sla().choose(options[2:], INTERVAL_MS) == 0


@pytest.mark.parametrize(
    "change", [{"target_ms": 0}, {"margin": 1.0}, {"margin": -0.1}, {"accuracy_tolerance": -1}]
)
def test_an_sla_that_makes_no_sense_is_refused(change):
    with pytest.raises(ValueError):
        sla(**change)


# ------------------------------------------------------------------------------ the candidates


def test_split_only_never_exits_and_exit_only_never_leaves_the_device(profiles):
    assert candidates("split_only", profiles, None) == [Candidate(k, 1.0) for k in range(21)]
    exits = candidates("exit_only", profiles, None)
    assert {c.k for c in exits} == {20}
    assert {c.tau for c in exits} == {row["tau"] for row in profiles.exits["by_tau"]}


def test_joint_has_the_plans_of_both_and_the_jpeg(profiles):
    joint = candidates("joint", profiles, JPEG_QUALITY)
    assert JPEG in joint
    assert set(joint) > set(candidates("split_only", profiles, None))
    assert set(joint) > set(candidates("exit_only", profiles, None))
    assert all(c.k > 4 for c in joint if c.tau < 1.0)  # the first exit is after block 4
    assert len(set(joint)) == len(joint)


def test_other_variants_are_not_scheduled(profiles):
    with pytest.raises(ValueError, match="not scheduled"):
        candidates("local", profiles, None)
    with pytest.raises(ValueError, match="jpeg_quality"):
        candidates("joint", profiles, None)


# ------------------------------------------------------------------------------ planning


@pytest.mark.parametrize(
    "bw_mbps, plan", [(50, JPEG), (5, JPEG), (1, LOCAL_EXITS), (0.5, LOCAL_EXITS)]
)
def test_joint_picks_the_expected_plan_on_the_saved_profiles(profiles, bw_mbps, plan):
    p = planner(profiles)
    p.update(link(bw_mbps), force=True)
    assert p.current == plan


def test_without_the_edge_or_a_known_link_only_local_plans_are_used(profiles):
    p = planner(profiles)
    assert p.current == LOCAL_EXITS
    p.update(link(20), force=True)
    assert p.current == JPEG
    assert p.update(None)  # at once, not after REPLAN_REQUESTS
    assert p.current == LOCAL_EXITS
    assert p.update(link(20))
    assert p.current == JPEG
    split = planner(profiles, "split_only")
    split.update(None)
    assert split.current == Candidate(20, 1.0)


def test_a_large_change_of_the_bandwidth_is_acted_on_at_once_and_a_small_one_is_not(profiles):
    p = planner(profiles)
    p.update(link(20), force=True)
    assert not p.update(link(17))
    assert p.update(link(0.5))
    assert p.current == LOCAL_EXITS


def test_the_edge_queue_is_looked_at_every_few_requests(profiles):
    p = planner(profiles)
    p.update(link(5), force=True)
    changed = [p.update(link(5, queue_len=30)) for _ in range(REPLAN_REQUESTS)]
    assert changed == [False] * (REPLAN_REQUESTS - 1) + [True]
    assert p.current == LOCAL_EXITS


def test_a_noisy_estimate_at_the_limit_does_not_make_the_plan_flap(profiles):
    p = planner(profiles)
    # The lowest bandwidth at which the JPEG is feasible, then 15% of noise around it.
    limit = next(
        bw / 100
        for bw in itertools.count(50)
        if p.sla.feasible(p._predict(JPEG, link(bw / 100)), INTERVAL_MS)
    )
    p.update(link(limit * 1.15), force=True)
    noise = [limit * factor for factor in (0.86, 1.15) * 30]
    assert sum(p.update(link(bw)) for bw in noise) <= 1


def test_requests_back_to_back_have_no_interval_to_keep(profiles):
    p = Planner(profiles, "joint", sla(), math.inf, JPEG_QUALITY)
    p.update(link(5), force=True)
    assert p.current == JPEG
