"""Summary and baseline figure (scripts/plots.py), on made-up runs with known statistics."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from edgeinf.common.logging import RequestLog

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "plots.py"
spec = importlib.util.spec_from_file_location("plots", SCRIPT)
plots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plots)

N_BLOCKS = 20  # MobileNetV2: k = 20 is local
RATE_HZ = 5  # one request every 200 ms
RAW_IMAGE_BYTES = 150_550
PNG_MAGIC = b"\x89PNG"


def _row(variant: str, latency_ms: float, wait_ms: float = 0.0, **changes) -> dict:
    local = variant == "local"
    row = {
        "timestamp": 1_791_450_000.0,
        "device_id": "device-1",
        "variant": variant,
        "k": N_BLOCKS if local else 0,
        "tau": 1.0,
        "exited_on_device": False,
        "latency_ms": latency_ms,
        "bytes_sent": 0 if local else RAW_IMAGE_BYTES,
        "correct": True,
        "bw_est_mbps": None,
        "edge_queue_len": None if local else 0,
        "edge_up": True,
        "wait_ms": wait_ms,
        "device_ms": latency_ms - wait_ms if local else 1.0,
        "rpc_ms": 0.0 if local else latency_ms - wait_ms - 1.0,
        "edge_queue_ms": None if local else 0.1,
        "edge_compute_ms": None if local else 3.0,
    }
    return row | changes


def _write_run(folder: Path, trace: str, rate_mbit: float, repeat: int, rows: list[dict]) -> None:
    stem = folder / f"{trace}_r{repeat}"
    with RequestLog(stem.with_suffix(".csv")) as log:
        for row in rows:
            log.write(row)
    record = {
        "config": {"model": "mobilenetv2", "rate_hz": RATE_HZ},
        "trace": {"name": trace, "rate_mbit": rate_mbit, "delay_ms": 20.0, "loss_pct": 0.0},
        "repeat": repeat,
        "blocks": [{"variant": "local", "n_blocks": N_BLOCKS}],
    }
    stem.with_suffix(".json").write_text(json.dumps(record))


@pytest.fixture
def results(tmp_path) -> Path:
    """Two repeats at 5 Mbps and one at 50 Mbps, with statistics that can be checked by hand."""
    folder = tmp_path / "baselines_mobilenetv2"
    # 5 Mbps, repeat 0: local has median 100 and p95 130. offload takes 264 ms a request, more
    # than the 200 ms between arrivals, so each request waits 64 ms longer than the one before.
    _write_run(
        folder,
        "static_5mbps",
        5.0,
        0,
        [_row("local", v) for v in (90.0, 100.0, 130.0)]
        + [_row("offload", 264.0 + 64.0 * i, wait_ms=64.0 * i) for i in range(3)],
    )
    # 5 Mbps, repeat 1: local has median 110 and p95 111; one wrong answer.
    _write_run(
        folder,
        "static_5mbps",
        5.0,
        1,
        [_row("local", 105.0), _row("local", 110.0, correct=False), _row("local", 111.0)]
        + [_row("offload", 270.0 + 70.0 * i, wait_ms=70.0 * i) for i in range(3)],
    )
    # 50 Mbps: offload is fast; one of its requests fell back, and so did not reach the edge.
    _write_run(
        folder,
        "static_50mbps",
        50.0,
        0,
        [_row("local", 96.0, edge_up=False), _row("local", 98.0)]
        + [_row("offload", 47.0), _row("offload", 150.0, edge_up=False, edge_queue_len=None)],
    )
    (folder / "static_1mbps_r0.csv.part").write_text("an interrupted run\n")
    return folder


def _cell(summary, rate_mbit: float, variant: str) -> dict:
    rows = summary[(summary["rate_mbit"] == rate_mbit) & (summary["variant"] == variant)]
    assert len(rows) == 1
    return rows.iloc[0].to_dict()


def test_runs_are_loaded_with_what_their_records_say(results):
    requests = plots.load_runs(results)
    assert len(requests) == 6 + 6 + 4  # the interrupted run is not read
    assert set(requests["model"]) == {"mobilenetv2"}
    assert set(requests["trace"]) == {"static_5mbps", "static_50mbps"}
    assert sorted(set(requests["rate_mbit"])) == [5.0, 50.0]
    assert sorted(set(requests["repeat"])) == [0, 1]
    assert set(requests["rate_hz"]) == {RATE_HZ}
    assert set(requests["n_blocks"]) == {N_BLOCKS}


def test_a_folder_without_runs_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no runs"):
        plots.load_runs(tmp_path)


def test_latency_is_summarised_per_repeat_and_then_over_the_repeats(results):
    local = _cell(plots.summarise(plots.load_runs(results)), 5.0, "local")
    assert local["model"] == "mobilenetv2" and local["trace"] == "static_5mbps"
    assert local["repeats"] == 2 and local["requests"] == 6
    assert local["median_ms"] == 105.0  # mean of the medians 100 and 110
    assert (local["median_min_ms"], local["median_max_ms"]) == (100.0, 110.0)
    assert local["p95_ms"] == 120.5  # mean of 130 and 111
    assert (local["p95_min_ms"], local["p95_max_ms"]) == (111.0, 130.0)
    assert local["service_ms"] == 105.0  # it never waited
    assert not local["overloaded"]


def test_a_variant_that_cannot_keep_up_is_flagged_by_its_service_time(results):
    summary = plots.summarise(plots.load_runs(results))
    slow = _cell(summary, 5.0, "offload")
    # Latency grows with the queue, the service time does not: 264 and 270 ms, mean 267.
    assert slow["median_ms"] == (328.0 + 340.0) / 2
    assert slow["service_ms"] == 267.0
    assert slow["utilisation"] == pytest.approx(267.0 / 200.0)  # work per time between arrivals
    assert slow["overloaded"]
    fast = _cell(summary, 50.0, "offload")
    assert fast["utilisation"] == pytest.approx((47.0 + 150.0) / 2 / 200.0)
    assert not fast["overloaded"]


def test_overload_is_judged_by_the_mean_service_time_not_the_median(tmp_path):
    # Nine fast requests and one that took 5 s (a timeout): the median says 50 ms, but on
    # average a request takes 545 ms, far more than the 200 ms between arrivals.
    folder = tmp_path / "run"
    rows = [_row("offload", 50.0) for _ in range(9)] + [_row("offload", 5000.0)]
    _write_run(folder, "static_5mbps", 5.0, 0, rows)
    cell = _cell(plots.summarise(plots.load_runs(folder)), 5.0, "offload")
    assert cell["service_ms"] == 50.0
    assert cell["utilisation"] == pytest.approx(545.0 / 200.0)
    assert cell["overloaded"]


def test_back_to_back_runs_have_no_utilisation_and_are_never_overloaded(tmp_path):
    folder = tmp_path / "run"
    _write_run(folder, "static_50mbps", 50.0, 0, [_row("local", 5000.0)])
    record_path = folder / "static_50mbps_r0.json"
    record = json.loads(record_path.read_text())
    record["config"]["rate_hz"] = None
    record_path.write_text(json.dumps(record))
    cell = _cell(plots.summarise(plots.load_runs(folder)), 50.0, "local")
    assert cell["utilisation"] != cell["utilisation"]  # not a number
    assert not cell["overloaded"]


def test_the_summary_says_where_the_time_of_a_request_goes(results):
    summary = plots.summarise(plots.load_runs(results))
    slow = _cell(summary, 5.0, "offload")
    # Per repeat: 1 ms on the device, 3.1 ms at the edge (0.1 waiting, 3 computing), and the
    # rest of the 264 or 270 ms of service on the network.
    assert slow["device_ms"] == pytest.approx(1.0)
    assert slow["edge_ms"] == pytest.approx(3.1)
    assert slow["network_ms"] == pytest.approx((259.9 + 265.9) / 2)
    assert slow["device_ms"] + slow["network_ms"] + slow["edge_ms"] == pytest.approx(
        slow["service_ms"]
    )
    # A local request has no network and no edge part.
    local = _cell(summary, 5.0, "local")
    assert local["device_ms"] == pytest.approx(105.0)
    assert local["network_ms"] != local["network_ms"] and local["edge_ms"] != local["edge_ms"]


def test_accuracy_bytes_and_fallbacks_are_counted_over_all_requests(results):
    summary = plots.summarise(plots.load_runs(results))
    local = _cell(summary, 5.0, "local")
    assert local["accuracy"] == pytest.approx(100 * 5 / 6)
    assert local["kb_sent"] == 0.0
    assert _cell(summary, 5.0, "offload")["kb_sent"] == pytest.approx(RAW_IMAGE_BYTES / 1024)

    # A local request (k = n) never needs the edge, so it cannot fall back, whatever edge_up says.
    assert _cell(summary, 50.0, "local")["fallbacks"] == 0
    assert _cell(summary, 50.0, "offload")["fallbacks"] == 1
    assert _cell(summary, 5.0, "offload")["fallbacks"] == 0


def test_summary_has_one_row_per_model_bandwidth_and_variant_in_a_fixed_order(results):
    summary = plots.summarise(plots.load_runs(results))
    assert list(zip(summary["rate_mbit"], summary["variant"], strict=True)) == [
        (5.0, "local"),
        (5.0, "offload"),
        (50.0, "local"),
        (50.0, "offload"),
    ]


def test_percentile_is_nearest_rank():
    values = [float(v) for v in range(1, 21)]
    assert plots.percentile(values, 0.95) == 19.0
    assert plots.percentile([3.0, 1.0, 2.0], 0.95) == 3.0
    assert plots.percentile([7.0], 0.95) == 7.0


def test_every_variant_of_the_project_has_its_own_colour():
    variants = ["local", "offload", "offload_jpeg", "split_only", "exit_only", "joint"]
    assert list(plots.VARIANT_COLOURS) == variants  # the order of CLAUDE.md
    assert len(set(plots.VARIANT_COLOURS.values())) == len(variants)


def test_the_baseline_figure_is_written(results, tmp_path):
    summary = plots.summarise(plots.load_runs(results))
    path = tmp_path / "figures" / "baselines_latency.png"
    plots.plot_baselines(summary, path)
    assert path.read_bytes()[:4] == PNG_MAGIC


def test_panels_show_every_bandwidth_when_the_models_have_different_ones(
    results, tmp_path, monkeypatch
):
    # The panels share the x axis, so the limits and ticks of one panel are those of all: a
    # model with fewer bandwidths (an unfinished run) must not cut off the other model's points.
    summary = plots.summarise(plots.load_runs(results))
    unfinished = summary[summary["rate_mbit"] == 5.0].assign(model="resnet18")
    figures = []
    monkeypatch.setattr(plots.plt, "close", figures.append)
    plots.plot_baselines(plots.pd.concat([summary, unfinished]), tmp_path / "figure.png")
    (figure,) = figures
    assert len(figure.axes) == 4
    for axes in figure.axes:
        low, high = axes.get_xlim()
        assert low < 5.0 and high > 50.0
        assert list(axes.get_xticks()) == [5.0, 50.0]


# ------------------------------------------------------------------------------ the predictor

# A model of four blocks with one exit after block 0, which answers 60% of the inputs at 0.5.
TOY = plots.Profiles(
    model="mobilenetv2",
    n_blocks=4,
    device={
        "device_ms": [1, 10, 20, 30, 40],
        "device_p95_ms": [2, 13, 25, 36, 48],
        "bytes": [1000, 5000, 2500, 1250, 0],
        "exit_blocks": [0],
        "exit_ms": [12],
        "exit_p95_ms": [15],
        "device_exits_ms": [1, 12, 22, 34, 44],
        "device_exits_p95_ms": [2, 15, 27, 40, 52],
    },
    edge={"edge_ms": [4, 3, 2, 1], "edge_p95_ms": [5, 4, 3, 2]},
    exits={
        "final_accuracy": 0.9,
        "by_tau": [{"tau": 0.5, "exit_rate": [0.6], "p_continue": [0.4], "accuracy": [0.85]}],
    },
    jpeg={},
)


def _pinned(k: int, tau: float, latency_ms: float, **changes) -> dict:
    return _row("pinned", latency_ms, k=k, tau=tau, **changes)


@pytest.fixture
def pinned_runs(tmp_path) -> Path:
    """Two repeats at 1 Mbps, 20 ms: all local without exits, and with the exit at tau 0.5."""
    folder = tmp_path / "predictor_mobilenetv2"
    exits = [{"exited_on_device": True}, {"exited_on_device": True}, {}, {"correct": False}]
    for repeat, shift in enumerate((0.0, 4.0)):
        rows = [_pinned(4, 1.0, value + shift, bw_est_mbps=2.0) for value in (38.0, 40.0, 48.0)]
        # A request that waited 100 ms for the device: its service time is what counts.
        rows.append(_pinned(4, 1.0, 142.0 + shift, wait_ms=100.0, bw_est_mbps=2.0))
        rows += [
            _pinned(4, 0.5, value, bw_est_mbps=2.0, **change)
            for value, change in zip((12.0, 13.0, 44.0, 51.0), exits, strict=True)
        ]
        _write_run(folder, "static_1mbps", 1.0, repeat, rows)
    return folder


def _plan(table, k: int, tau: float) -> dict:
    rows = table[(table["k"] == k) & (table["tau"] == tau)]
    assert len(rows) == 1
    return rows.iloc[0].to_dict()


def test_a_cell_is_compared_by_its_service_time_per_repeat(pinned_runs):
    table = plots.validate(plots.load_runs(pinned_runs), {"mobilenetv2": TOY})
    assert len(table) == 2
    plain = _plan(table, 4, 1.0)
    # Repeat 0: service times 38, 40, 48, 42 (mean 42, p95 48); repeat 1 is 4 ms slower.
    assert plain["mean_ms"] == pytest.approx(44.0)
    assert plain["p95_ms"] == pytest.approx(50.0)
    assert (plain["predicted_mean_ms"], plain["predicted_p95_ms"]) == (40, 48)
    assert plain["mean_error_pct"] == pytest.approx(100 * (40 - 44) / 44)
    assert plain["p95_error_pct"] == pytest.approx(100 * (48 - 50) / 50)
    assert (plain["repeats"], plain["requests"]) == (2, 8)
    assert plain["compared"]


def test_exit_share_and_accuracy_are_set_against_the_profile(pinned_runs):
    table = plots.validate(plots.load_runs(pinned_runs), {"mobilenetv2": TOY})
    exits = _plan(table, 4, 0.5)
    assert (exits["exit_share"], exits["predicted_exit_share"]) == (50.0, pytest.approx(60.0))
    assert (exits["accuracy"], exits["predicted_accuracy"]) == (75.0, pytest.approx(85.0))
    assert exits["predicted_mean_ms"] == pytest.approx(0.6 * 12 + 0.4 * 44)
    # 40% take the slow path, so the p95 is its quantile 0.875, between its median and its p95.
    assert exits["predicted_p95_ms"] == pytest.approx(44 + (0.875 - 0.5) / 0.45 * (52 - 44))


def test_overloaded_cells_and_cells_with_fallbacks_are_left_out_of_the_error(tmp_path):
    folder = tmp_path / "predictor_mobilenetv2"
    rows = [_pinned(4, 1.0, 40.0)] * 3
    rows += [_pinned(2, 1.0, 300.0 + 100.0 * i, wait_ms=100.0 * i) for i in range(3)]  # 5 a second
    rows += [_pinned(3, 1.0, 60.0), _pinned(3, 1.0, 90.0, edge_up=False)]
    _write_run(folder, "static_1mbps", 1.0, 0, rows)
    table = plots.validate(plots.load_runs(folder), {"mobilenetv2": TOY})
    assert [_plan(table, k, 1.0)["compared"] for k in (4, 2, 3)] == [True, False, False]
    assert _plan(table, 2, 1.0)["overloaded"] and _plan(table, 3, 1.0)["fallbacks"] == 1

    (summary,) = plots.error_summary(table).to_dict("records")
    assert (summary["model"], summary["cells"], summary["left_out"]) == ("mobilenetv2", 1, 2)
    assert summary["mean_predicted_median_error_pct"] == pytest.approx(0.0)
    assert summary["p95_predicted_median_error_pct"] == pytest.approx(20.0)  # 48 against 40
    assert summary["mean_predicted_within_target"] == 1
    assert summary["p95_predicted_within_target"] == 0


def test_predictions_are_also_made_from_what_the_device_estimated(tmp_path):
    folder = tmp_path / "predictor_mobilenetv2"
    _write_run(folder, "static_1mbps", 1.0, 0, [_pinned(2, 1.0, 62.0, bw_est_mbps=2.0)] * 2)
    record_path = folder / "static_1mbps_r0.json"
    record = json.loads(record_path.read_text())
    record["blocks"] = [{"n_blocks": N_BLOCKS, "link": {"rtt_ms": rtt}} for rtt in (21.0, 23.0)]
    record_path.write_text(json.dumps(record))
    (cell,) = plots.validate(plots.load_runs(folder), {"mobilenetv2": TOY}).to_dict("records")
    assert cell["predicted_mean_ms"] == pytest.approx(20 + 20 + 20 + 2)  # 1 Mbit/s, 20 ms
    assert (cell["bw_est_mbps"], cell["rtt_est_ms"]) == (2.0, 22.0)
    assert cell["est_mean_ms"] == pytest.approx(20 + 10 + 22 + 2)  # 2 Mbit/s, 22 ms


def test_without_estimates_only_the_prediction_from_the_trace_is_made(pinned_runs):
    table = plots.validate(plots.load_runs(pinned_runs), {"mobilenetv2": TOY})
    assert table["est_mean_ms"].isna().all()  # these made-up records have no RTT estimate


def test_the_validation_figure_is_written(pinned_runs, tmp_path):
    table = plots.validate(plots.load_runs(pinned_runs), {"mobilenetv2": TOY})
    path = tmp_path / "figures" / "validation.png"
    plots.plot_validation(table, path)
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_the_summary_still_works_on_runs_of_pinned_plans(pinned_runs):
    summary = plots.summarise(plots.load_runs(pinned_runs))
    assert set(summary["variant"]) == {"pinned"}


# ------------------------------------------------------------------------------ the main results


SLA = {"target_ms": 100, "margin": 0.1, "accuracy_tolerance": 0.005}


def _with_sla(folder: Path, **config) -> None:
    for path in folder.glob("*.json"):
        record = json.loads(path.read_text())
        record["config"] |= {"sla": SLA, **config}
        path.write_text(json.dumps(record))


def test_the_share_within_the_target_and_the_number_of_devices_are_in_the_summary(tmp_path):
    for count in (1, 4):
        folder = tmp_path / f"{count}"
        rows = [_row("local", 90.0), _row("local", 110.0), _row("local", 100.0), _row("local", 95)]
        _write_run(folder, "static_5mbps", 5, 0, rows)
        _with_sla(folder, devices=[f"device-{i}" for i in range(count)])
    summary = plots.summarise(
        pd.concat([plots.load_runs(tmp_path / "1"), plots.load_runs(tmp_path / "4")])
    )
    assert summary["devices"].tolist() == [1, 4]
    assert summary["within_target"].tolist() == [75.0, 75.0]
    summary["target_ms"] = 100.0
    plots.plot_main(summary, tmp_path / "figure", plots.MAIN_STATISTICS)
    assert (tmp_path / "figure.png").read_bytes().startswith(PNG_MAGIC)


@pytest.fixture
def timeline_runs(tmp_path) -> Path:
    """joint, 1 request per second: the link drops at 10 s and the plan changes 2 s later."""
    start = 1_791_450_000.0
    rows = []
    for second in range(20):
        local = second >= 12
        latency_ms = 300.0 if 10 <= second < 12 else 50.0
        changes = {"timestamp": start + second, "bw_est_mbps": 5.0}
        if local:
            changes |= {"k": N_BLOCKS, "tau": 0.6, "exited_on_device": True}
            changes |= {"edge_compute_ms": None}
        rows.append(_row("joint", latency_ms, **changes))
    _write_run(tmp_path, "step", 50, 0, rows)
    _with_sla(tmp_path)
    path = tmp_path / "step_r0.json"
    record = json.loads(path.read_text())
    event = {"event": "link 0.5 Mbit/s", "began": start + 9.8, "done": start + 10.0}
    block = {"round": 0, "variant": "joint", "n_blocks": N_BLOCKS, "events": [event]}
    record["blocks"] = [{**block, "round": None, "events": []}, block]
    path.write_text(json.dumps(record))
    return tmp_path


def test_the_phases_of_a_block_say_how_fast_the_plan_changed(timeline_runs):
    requests, events = plots.load_timeline(timeline_runs)
    before, after = plots.phases(requests, events).to_dict("records")
    assert (before["requests"], after["requests"]) == (10, 10)
    assert after["event_s"] == pytest.approx(0.2)
    assert before["within_target"] == 100.0
    assert after["within_target"] == 80.0
    assert after["within_target_first"] == 60.0
    assert after["reaction_s"] == pytest.approx(2.2)  # from the beginning of the event
    assert after["edge_share"] == 20.0


def test_a_reaction_is_timed_by_when_the_request_was_served_not_when_it_was_due(timeline_runs):
    requests, events = plots.load_timeline(timeline_runs)
    requests["wait_ms"] = 1000.0  # a backlog of one second
    after = plots.phases(requests, events).to_dict("records")[1]
    assert after["reaction_s"] == pytest.approx(3.2)


def test_the_return_to_the_edge_is_timed_only_if_the_edge_was_left(timeline_runs):
    requests, events = plots.load_timeline(timeline_runs)
    assert pd.isna(plots.phases(requests, events)["edge_again_s"].iloc[1])
    requests["answer"] = ["exit on the device" if t < 12 else "edge" for t in requests["t_s"]]
    events["event"], events["done_s"] = "edge start", 12.0
    after = plots.phases(requests, events).to_dict("records")[1]
    assert after["edge_again_s"] == pytest.approx(2.2)
    assert after["within_target_first"] == 100.0  # counted from when the edge served again


def test_the_p95_of_a_phase_is_averaged_over_the_repeats(timeline_runs):
    requests, events = plots.load_timeline(timeline_runs)
    slower = requests.assign(repeat=1, latency_ms=requests["latency_ms"] + 100.0)
    both = pd.concat([requests, slower]), pd.concat([events, events.assign(repeat=1)])
    assert plots.phases(*both)["p95_ms"].iloc[0] == pytest.approx(100.0)


def test_the_accuracy_is_set_against_local_on_the_same_images(tmp_path):
    for repeat, wrong in ((0, 1), (1, 2)):  # the images of repeat 1 are harder
        rows = [_row("local", 90.0, correct=i >= wrong) for i in range(4)]
        rows += [_row("offload", 90.0, correct=i > wrong) for i in range(4)]
        _write_run(tmp_path, "static_5mbps", 5, repeat, rows)
    summary = plots.summarise(plots.load_runs(tmp_path)).set_index("variant")
    assert summary.loc["local", "accuracy_gain"] == 0
    assert summary.loc["offload", "accuracy_gain"] == -25.0
    assert summary.loc["offload", "accuracy_gain_min"] == -25.0


def test_the_timeline_is_drawn(timeline_runs, tmp_path):
    plots.plot_timeline(*plots.load_timeline(timeline_runs), tmp_path / "figure")
    assert (tmp_path / "figure.png").read_bytes().startswith(PNG_MAGIC)
