"""The pure parts of scripts/run_experiment.py: config checks, traces, and the order of a run."""

import csv
import importlib.util
import math
import time
from collections import Counter
from pathlib import Path

import pytest

from edgeinf.common.logging import FIELDS

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "run_experiment.py"
spec = importlib.util.spec_from_file_location("run_experiment", SCRIPT)
run_experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_experiment)

VARIANTS = ["local", "offload", "offload_jpeg"]
N_FRAMES = 3925  # the test split
CONFIG = {
    "seed": 0,
    "model": "mobilenetv2",
    "checkpoint": "checkpoints/exits_mobilenetv2.pt",
    "frames": "data/frames",
    "split": "test",
    "devices": ["device-1"],
    "variants": VARIANTS,
    "jpeg_quality": 75,
    "rate_hz": 5,
    "traces": ["static_1mbps", "static_50mbps"],
    "repeats": 3,
    "rounds": 4,
    "block_requests": 25,
    "block_warmup": 5,
    "warmup_requests": 50,
    "rpc_timeout_s": 5.0,
}
SLA = {"target_ms": 100, "margin": 0.10, "accuracy_tolerance": 0.005}
SHIPPED_CONFIGS = sorted(
    path
    for prefix in (
        "baselines",
        "smoke",
        "calibration_runtime",
        "predictor",
        "main",
        "step",
        "outage",
        "margin0",
    )
    for path in (REPO_ROOT / "experiments" / "configs").glob(f"{prefix}*.yaml")
)


# ------------------------------------------------------------------------------ config


def test_a_complete_config_is_accepted():
    run_experiment.check_config(CONFIG)
    run_experiment.check_config({**CONFIG, "rate_hz": None})  # back to back, for calibration


def test_unknown_and_missing_keys_are_refused():
    with pytest.raises(ValueError, match="bandwidth"):
        run_experiment.check_config({**CONFIG, "bandwidth": 5})
    without = {key: value for key, value in CONFIG.items() if key != "rate_hz"}
    with pytest.raises(ValueError, match="rate_hz"):
        run_experiment.check_config(without)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"variants": ["local", "joint"]}, "sla"),  # what it is planned for is missing
        ({"variants": ["joint"], "sla": {**SLA, "margin": 2}}, "margin"),
        ({"variants": ["joint"], "sla": SLA, "jpeg_quality": None}, "jpeg_quality"),
        ({"variants": ["fastest"]}, "fastest"),
        ({"edge_outage": {"stop_s": 50, "start_s": 30}}, "edge_outage"),
        ({"variants": []}, "variants"),
        ({"variants": ["local", "local"]}, "variants"),
        ({"jpeg_quality": None}, "jpeg_quality"),  # offload_jpeg is among the variants
        ({"devices": ["device-1", "device-1"]}, "devices"),
        ({"devices": []}, "devices"),
        ({"split": "train"}, "split"),
        ({"rate_hz": 0}, "rate_hz"),
        ({"repeats": 0}, "repeats"),
        ({"rounds": 0}, "rounds"),
        ({"block_requests": 0}, "block_requests"),
        ({"block_warmup": -1}, "block_warmup"),
        ({"traces": []}, "traces"),
        ({"model": "vgg16"}, "vgg16"),
    ],
)
def test_values_that_cannot_be_run_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        run_experiment.check_config({**CONFIG, **change})


PINNED = {"variant": "pinned", "k": 5, "tau": 0.9}


def test_a_plan_can_be_written_out_instead_of_a_variant_name():
    config = {**CONFIG, "variants": ["local", PINNED, {**PINNED, "tau": 1.0}]}
    run_experiment.check_config(config)
    assert run_experiment.plans(config) == [
        {"label": "local", "variant": "local"},
        {"label": "pinned k=5 tau=0.9", "variant": "pinned", "k": 5, "tau": 0.9},
        {"label": "pinned k=5 tau=1.0", "variant": "pinned", "k": 5, "tau": 1.0},
    ]


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({**PINNED, "variant": "joint"}, "pinned"),  # only a pinned plan is written out
        ({"variant": "pinned", "k": 5}, "tau"),
        ({**PINNED, "k": -1}, "k"),
        ({**PINNED, "k": 2.5}, "k"),
        ({**PINNED, "tau": 0}, "tau"),
        ({**PINNED, "tau": 1.2}, "tau"),
        ({**PINNED, "jpeg_quality": 50}, "keys"),
    ],
)
def test_a_plan_that_cannot_be_served_is_refused(entry, message):
    with pytest.raises(ValueError, match=message):
        run_experiment.check_config({**CONFIG, "variants": [entry]})


def test_the_same_plan_twice_is_refused():
    with pytest.raises(ValueError, match="different"):
        run_experiment.check_config({**CONFIG, "variants": [PINNED, dict(PINNED)]})


def test_pinned_plans_take_turns_like_variants_and_their_jobs_carry_the_plan():
    config = {**CONFIG, "variants": ["offload_jpeg", PINNED, {**PINNED, "k": 20}]}
    blocks = run_experiment.plan_run(config, repeat=0, trace="static_1mbps", n_frames=N_FRAMES)
    first_round = [block for block in blocks if block["round"] == 0]
    assert [block["variant"] for block in first_round] == [
        "offload_jpeg",
        "pinned k=5 tau=0.9",
        "pinned k=20 tau=0.9",
    ]
    job = run_experiment.job(config, first_round[2])
    assert (job["variant"], job["k"], job["tau"]) == ("pinned", 20, 0.9)
    assert "label" not in job
    assert "k" not in run_experiment.job(config, first_round[0])


def test_jpeg_quality_may_be_left_out_when_no_variant_uses_it():
    run_experiment.check_config({**CONFIG, "variants": ["local", "offload"], "jpeg_quality": None})


@pytest.mark.parametrize("path", SHIPPED_CONFIGS, ids=lambda path: path.name)
def test_the_configs_in_the_repository_are_valid_and_their_traces_exist(path):
    config = run_experiment.load_config(path)
    for trace in config["traces"]:
        assert run_experiment.read_trace(run_experiment.TRACE_DIR / f"{trace}.csv")
    # The checkpoint with exit heads, which is the one the edge serves (scripts/gen_compose.py).
    assert (REPO_ROOT / config["checkpoint"]).name == f"exits_{config['model']}.pt"


def test_both_models_have_a_baseline_config_at_the_agreed_rates_and_bandwidths():
    rates = {}
    for path in SHIPPED_CONFIGS:
        if path.name.startswith("baselines_"):
            config = run_experiment.load_config(path)
            rates[config["model"]] = config["rate_hz"]
            assert config["variants"] == VARIANTS
            assert config["repeats"] >= 3 and config["warmup_requests"] >= 50
            assert config["traces"] == [f"static_{mbps}mbps" for mbps in (1, 5, 10, 20, 50)]
            assert config["split"] == "test"
    assert rates == {"mobilenetv2": 5, "resnet18": 2}  # report log, D19


# ------------------------------------------------------------------------------ traces


def _trace(tmp_path, text: str) -> Path:
    path = tmp_path / "trace.csv"
    path.write_text(text)
    return path


def test_a_static_trace_is_one_netem_setting(tmp_path):
    rows = run_experiment.read_trace(
        _trace(tmp_path, "time_s,rate_mbit,delay_ms,loss_pct\n0,5,20,0\n")
    )
    assert rows == [{"time_s": 0.0, "rate_mbit": 5.0, "delay_ms": 20.0, "loss_pct": 0.0}]
    assert run_experiment.setting(rows[0]) == (5.0, 20.0, 0.0)


def _row(time_s, rate_mbit):
    return {"time_s": time_s, "rate_mbit": rate_mbit, "delay_ms": 20.0, "loss_pct": 0.0}


class _FakeTestbed:
    """Notes what is done to the testbed instead of doing it."""

    def __init__(self, monkeypatch):
        self.calls = []
        monkeypatch.setattr(run_experiment, "netem", lambda *a: self.calls.append(("netem", *a)))
        monkeypatch.setattr(run_experiment, "start_edge", lambda: self.calls.append(("start",)))
        monkeypatch.setattr(run_experiment, "_output", lambda *a: self.calls.append(a[:2]))


class _FakeAgent:
    def __init__(self, device, serve_s):
        self.device, self.serve_s, self.jobs = device, serve_s, []

    def send(self, job):
        self.jobs.append(job)

    def receive(self):
        time.sleep(self.serve_s)
        job = self.jobs[-1]
        row = dict.fromkeys(FIELDS, 0) | {"device_id": self.device, "variant": job["variant"]}
        rows = [row] * (len(job["indices"]) - job["warmup"])
        return {"rows": rows, "minor_faults": 0, "n_blocks": 20, "link": {}}


def test_the_events_of_a_block_are_the_later_settings_and_the_outage(monkeypatch):
    testbed = _FakeTestbed(monkeypatch)
    config = {**CONFIG, "devices": ["a", "b"], "edge_outage": {"stop_s": 10, "start_s": 40}}
    events = run_experiment.block_events(config, [_row(0, 50), _row(30, 0.5)])
    assert [event[0] for event in events] == [10, 30, 40]
    for _, _, act in events:
        act()
    assert testbed.calls == [
        ("docker", "stop"),
        ("netem", "a", 0.5, 20.0, 0.0),
        ("netem", "b", 0.5, 20.0, 0.0),
        ("start",),
    ]
    assert run_experiment.block_events(CONFIG, [_row(0, 50)]) == []


def test_every_block_replays_the_trace_and_all_devices_serve_it_together(monkeypatch, tmp_path):
    testbed = _FakeTestbed(monkeypatch)
    agents = {name: _FakeAgent(name, serve_s=0.05) for name in ("a", "b")}
    config = {**CONFIG, "devices": ["a", "b"], "rounds": 1, "block_requests": 3}
    settings = [_row(0, 50), _row(0.01, 0.5), _row(60, 50)]  # the last one is never reached
    path = tmp_path / "run.csv"
    records = run_experiment.run_once(config, agents, 0, "step", settings, N_FRAMES, path)
    assert [record["round"] for record in records] == [None] * 3 + [0] * 3
    for record in records:
        expected = [] if record["round"] is None else ["link 0.5 Mbit/s"]
        assert [event["event"] for event in record["events"]] == expected
    assert testbed.calls[:4] == [
        ("netem", device, rate, 20.0, 0.0) for rate in (50, 0.5) for device in ("a", "b")
    ]
    with path.open() as f:
        devices = Counter(row["device_id"] for row in csv.DictReader(f))
    assert devices == {"a": 9, "b": 9}
    for one, other in zip(agents["a"].jobs, agents["b"].jobs, strict=True):
        assert one["variant"] == other["variant"]
        assert one["indices"] != other["indices"]
        assert 0 < abs(one["start_at"] - other["start_at"]) < 0.2  # their arrivals do not coincide


def test_the_shift_between_devices_is_the_same_for_every_variant_and_differs_by_round():
    shifts = {
        (round_, device): run_experiment.phase_s(CONFIG, 0, "static_1mbps", round_, device)
        for round_ in range(4)
        for device in ("a", "b")
    }
    assert all(0 <= shift < 0.2 for shift in shifts.values())
    assert len(set(shifts.values())) == 8
    assert run_experiment.phase_s(CONFIG, 0, "static_1mbps", 0, "a") == shifts[0, "a"]


def test_an_error_in_an_event_ends_the_run():
    def fail():
        raise RuntimeError("no such container")

    with pytest.raises(RuntimeError, match="no such container"):
        with run_experiment.Replay([(0.0, "edge stop", fail)]):
            time.sleep(0.05)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "time_s,rate_mbit,delay_ms,loss_pct\n",  # no setting at all
        "time_s,rate_mbit,delay_ms\n0,5,20\n",  # a column is missing
        "time_s,rate_mbit,delay_ms,loss_pct\n10,5,20,0\n",  # does not start at time 0
        "time_s,rate_mbit,delay_ms,loss_pct\n0,5,20,0\n0,2,20,0\n",  # time does not advance
        "time_s,rate_mbit,delay_ms,loss_pct\n0,0,20,0\n",  # no bandwidth
    ],
)
def test_malformed_traces_are_refused(tmp_path, text):
    with pytest.raises(ValueError):
        run_experiment.read_trace(_trace(tmp_path, text))


# ------------------------------------------------------------------------------ order of a run


def test_every_round_serves_every_variant_once_in_a_rotating_order():
    assert run_experiment.block_order(VARIANTS, rounds=4, shift=0) == [
        ["local", "offload", "offload_jpeg"],
        ["offload", "offload_jpeg", "local"],
        ["offload_jpeg", "local", "offload"],
        ["local", "offload", "offload_jpeg"],
    ]
    # Another repeat starts the rotation elsewhere.
    assert run_experiment.block_order(VARIANTS, rounds=1, shift=2) == [
        ["offload_jpeg", "local", "offload"]
    ]


def test_over_as_many_rounds_as_variants_each_variant_is_first_once():
    order = run_experiment.block_order(VARIANTS, rounds=len(VARIANTS), shift=1)
    assert sorted(blocks[0] for blocks in order) == sorted(VARIANTS)
    assert sorted(blocks[-1] for blocks in order) == sorted(VARIANTS)


def test_frames_are_drawn_by_seed_without_repetition():
    first = run_experiment.draw_frames(N_FRAMES, 120, "0/0/static_1mbps")
    assert first == run_experiment.draw_frames(N_FRAMES, 120, "0/0/static_1mbps")
    assert first != run_experiment.draw_frames(N_FRAMES, 120, "0/1/static_1mbps")
    assert first != run_experiment.draw_frames(N_FRAMES, 120, "0/0/static_5mbps")
    assert len(set(first)) == 120 and all(0 <= index < N_FRAMES for index in first)
    with pytest.raises(ValueError, match="frames"):
        run_experiment.draw_frames(100, 120, "0/0/static_1mbps")


def test_a_run_is_a_warmup_and_then_the_rounds():
    blocks = run_experiment.plan_run(CONFIG, repeat=0, trace="static_1mbps", n_frames=N_FRAMES)
    warmup = [block for block in blocks if block["round"] is None]
    measured = [block for block in blocks if block["round"] is not None]
    assert blocks == warmup + measured  # the warm-up comes first

    # At least 50 requests before anything is logged, spread over the variants, none logged.
    assert [block["variant"] for block in warmup] == VARIANTS
    assert sum(len(block["indices"]) for block in warmup) >= CONFIG["warmup_requests"]
    assert all(block["warmup"] == len(block["indices"]) for block in warmup)
    assert len({len(block["indices"]) for block in warmup}) == 1
    assert len(warmup[0]["indices"]) == math.ceil(CONFIG["warmup_requests"] / len(VARIANTS))

    # Then rounds x variants blocks; each logs block_requests after block_warmup unlogged ones.
    assert len(measured) == CONFIG["rounds"] * len(VARIANTS)
    assert all(block["warmup"] == CONFIG["block_warmup"] for block in measured)
    assert all(len(block["indices"]) == 30 for block in measured)
    logged = Counter()
    for block in measured:
        logged[block["variant"]] += len(block["indices"]) - block["warmup"]
    assert logged == {variant: 100 for variant in VARIANTS}
    assert [block["round"] for block in measured] == [r for r in range(4) for _ in VARIANTS]


def test_within_a_round_all_variants_serve_the_same_frames_and_rounds_differ():
    blocks = run_experiment.plan_run(CONFIG, repeat=0, trace="static_1mbps", n_frames=N_FRAMES)
    by_round: dict[int, list[list[int]]] = {}
    for block in blocks:
        if block["round"] is not None:
            by_round.setdefault(block["round"], []).append(block["indices"])
    for indices in by_round.values():
        assert indices[0] == indices[1] == indices[2]
    used = [index for indices in by_round.values() for index in indices[0]]
    assert len(set(used)) == len(used) == CONFIG["rounds"] * 30


def test_the_order_and_the_frames_depend_on_the_repeat_and_the_trace():
    def run(repeat, trace):
        return run_experiment.plan_run(CONFIG, repeat=repeat, trace=trace, n_frames=N_FRAMES)

    assert run(0, "static_1mbps") == run(0, "static_1mbps")
    first = [block["variant"] for block in run(0, "static_1mbps") if block["round"] == 0]
    second = [block["variant"] for block in run(1, "static_1mbps") if block["round"] == 0]
    assert first == VARIANTS and second == VARIANTS[1:] + VARIANTS[:1]
    assert run(0, "static_1mbps")[-1]["indices"] != run(1, "static_1mbps")[-1]["indices"]
    assert run(0, "static_1mbps")[-1]["indices"] != run(0, "static_50mbps")[-1]["indices"]


def test_a_job_tells_the_agent_everything_it_needs():
    block = {"round": 2, "variant": "offload_jpeg", "indices": [7, 3, 9], "warmup": 1}
    assert run_experiment.job(CONFIG, block) == {
        "checkpoint": "checkpoints/exits_mobilenetv2.pt",
        "frames_dir": "data/frames",
        "split": "test",
        "indices": [7, 3, 9],
        "variant": "offload_jpeg",
        "jpeg_quality": 75,
        "rate_hz": 5,
        "warmup": 1,
        "timeout_s": 5.0,
        "sla": None,
    }


# ------------------------------------------------------------------------------ stale images


def _tree(root: Path) -> Path:
    (root / "edge").mkdir(parents=True)
    (root / "rpc").mkdir()
    (root / "edge" / "server.py").write_text("PORT = 50051\n")
    (root / "rpc" / "inference_pb2.py").write_text("# generated\n")
    return root


def test_the_source_hash_changes_with_the_code_and_only_with_the_code(tmp_path):
    root = _tree(tmp_path / "edgeinf")
    before = run_experiment.source_hash([], root)
    assert before == run_experiment.source_hash([], root)

    # Generated stubs differ between images, and caches are not code.
    (root / "rpc" / "inference_pb2.py").write_text("# generated by another grpcio\n")
    (root / "edge" / "__pycache__").mkdir()
    (root / "edge" / "__pycache__" / "server.cpython-311.pyc").write_bytes(b"\x00")
    assert run_experiment.source_hash([], root) == before

    (root / "edge" / "server.py").write_text("PORT = 50052\n")
    changed = run_experiment.source_hash([], root)
    assert changed != before
    (root / "edge" / "server.py").rename(root / "edge" / "service.py")
    assert run_experiment.source_hash([], root) not in (before, changed)  # a rename counts


def test_deep_sleep_is_read_from_the_deepest_state(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiment, "CPU_IDLE", str(tmp_path / "cpu{cpu}"))
    assert run_experiment.deep_sleep_off("2") is None
    for state, disabled in (("state0", "0"), ("state3", "1")):
        (tmp_path / "cpu2" / state).mkdir(parents=True)
        (tmp_path / "cpu2" / state / "disable").write_text(disabled + "\n")
    assert run_experiment.deep_sleep_off("2") is True
    (tmp_path / "cpu2" / "state3" / "disable").write_text("0\n")
    assert run_experiment.deep_sleep_off("2") is False


def test_a_repeat_that_does_not_exist_is_refused():
    config = REPO_ROOT / "experiments" / "configs" / "main_1client.yaml"
    with pytest.raises(ValueError, match="no repeat 3"):
        run_experiment.run(config, only=3)
