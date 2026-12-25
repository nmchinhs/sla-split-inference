"""The screen of scripts/demo.py: what it says about the answers so far."""

import importlib.util
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("demo", REPO_ROOT / "scripts" / "demo.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

N_BLOCKS = 20
CONFIG = demo.runner.load_config(REPO_ROOT / "experiments" / "configs" / "demo.yaml")


def make_row(latency_ms=30.0, k=0, tau=1.0, bytes_sent=6800, edge_up=True, exited=False):
    return {
        "k": k,
        "tau": tau,
        "latency_ms": latency_ms,
        "bytes_sent": bytes_sent,
        "edge_up": edge_up,
        "exited_on_device": exited,
        "bw_est_mbps": 48.0,
        "correct": True,
    }


def plain(lines):
    return [re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", line) for line in lines]


def test_plans_in_words():
    assert demo.describe_plan(make_row(), N_BLOCKS) == "send the image to the edge"
    local = demo.describe_plan(make_row(k=20, tau=0.6), N_BLOCKS)
    assert local == "run all 20 blocks on the device, leaving at an exit from confidence 0.6"
    split = demo.describe_plan(make_row(k=8), N_BLOCKS)
    assert split == "run blocks 0-7 on the device, the rest on the edge"


def test_a_column_is_the_slowest_request_of_its_second():
    rows = [make_row(30), make_row(150, k=20, bytes_sent=0), make_row(40)]
    assert demo.seconds(rows, rate_hz=2, count=3) == [(150, False), (40, True), None]


def test_a_request_that_fell_back_did_not_use_the_edge():
    assert demo.seconds([make_row(edge_up=False)], rate_hz=5, count=1) == [(30, False)]


def test_chart_height_follows_the_latency():
    lines = plain(demo.chart([(100.0, True), (500.0, True), (5.0, False)], target_ms=100))
    bars = ["".join(line[demo.LABEL_WIDTH + i] for line in lines) for i in range(3)]
    assert bars[0] == " " * 5 + "█" * 5
    assert bars[1] == demo.CUT_MARK + "█" * 9
    assert bars[2].strip(" ╌") == "▂"


def test_screen_counts_the_answers_in_time_and_fits_its_width():
    rows = [make_row(30)] * 3 + [make_row(140, k=20, tau=0.6, bytes_sent=0, exited=True)]
    lines = plain(demo.screen(rows, ["message"], 0.5, "down", CONFIG, N_BLOCKS))
    text = "\n".join(lines)
    assert "0.5 Mbit/s" in text and "DOWN" in text
    assert "all  75%" in text
    assert "k = 20, tau = 0.6" in text
    assert lines[-1] == "message"
    assert max(map(len, lines)) <= demo.LABEL_WIDTH + CONFIG["block_requests"] / 5 + 2
    demo.screen([], [], 50, "up", CONFIG, 0)  # before the first answer


def test_the_scenario_of_the_video_can_be_shown():
    demo.check(CONFIG)
    trace = demo.runner.read_trace(demo.runner.TRACE_DIR / f"{CONFIG['traces'][0]}.csv")
    events = [name for _, name, _ in demo.runner.block_events(CONFIG, trace)]
    assert events == ["link 0.5 Mbit/s", "link 50 Mbit/s", "edge stop", "edge start"]


@pytest.mark.parametrize(
    "change", [{"rounds": 2}, {"variants": ["joint", "local"]}, {"sla": None}, {"block_warmup": 5}]
)
def test_other_configs_are_refused(change):
    with pytest.raises(ValueError):
        demo.check(CONFIG | change)
