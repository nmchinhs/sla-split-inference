"""Summaries and figures from the request CSVs that scripts/run_experiment.py writes to results/.

    python scripts/plots.py summary results/<name> [results/<name> ...]
    python scripts/plots.py baselines results/baselines_mobilenetv2 results/baselines_resnet18
    python scripts/plots.py predictor results/predictor_mobilenetv2 results/predictor_resnet18
    python scripts/plots.py main results/main_1client results/main_4clients
    python scripts/plots.py step results/step_1client
    python scripts/plots.py outage results/outage

`summary` prints one line per model, bandwidth and variant. `baselines` also writes that table to
experiments/baselines/summary.csv and the figure to figures/baselines_latency.png and .pdf.
`predictor` compares every cell of a run of fixed plans with what scheduler/predictor.py says
(see `validate`), and writes experiments/predictor/validation.csv and
figures/predictor_validation.png and .pdf. `main` compares all variants over bandwidth, one column
per number of devices: experiments/main/summary.csv, figures/main_sla and figures/main_bytes.
`step` and `outage` show single requests over the time of a block in which the link or the edge
changed: figures/step_timeline and outage_timeline, and what happened in each phase of the block
in experiments/main/step_phases.csv and outage_phases.csv.

How a cell is summarised. The median and the 95th percentile of the latency are taken per repeat
and then averaged over the repeats; the lowest and highest repeat give the spread. A request's
service time is its latency without the time it waited for the device to become free; it is
split into the device's own work, the time at the edge (waiting and computing there) and the
rest of the round trip, which is the network. These are medians over the requests that the edge
answered, per repeat and then averaged. If the
mean service time is longer than the time between two arrivals (utilisation above 1), the
variant cannot keep up at that rate: its queue grows for as long as requests keep arriving, so
its latency says how long the run was, not how fast the variant is. Such cells are flagged as
overloaded and drawn with hollow markers.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator  # noqa: E402

from edgeinf.scheduler.predictor import Link, Profiles, load_profiles, predict  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = REPO_ROOT / "experiments" / "baselines" / "summary.csv"
FIGURE_PATH = REPO_ROOT / "figures" / "baselines_latency"

P95 = 0.95
MS_PER_S = 1000.0
BYTES_PER_KB = 1024
PERCENT = 100.0
SUMMARY_DECIMALS = 2
WIDE_AXIS = 100  # ratio of its ends from which a log axis is labelled at powers of ten only
NARROW_AXIS = 10  # smallest ratio of the ends of the bandwidth estimate's log axis

# One colour per variant, the same in every figure. The order is the project's order of
# variants; the first three were checked for colour-blind separation as a set (all pairs).
VARIANT_COLOURS = {
    "local": "#2a78d6",  # blue
    "offload": "#eb6834",  # orange
    "offload_jpeg": "#1baf7a",  # aqua
    "split_only": "#eda100",  # yellow
    "exit_only": "#e87ba4",  # magenta
    "joint": "#008300",  # green
}
MODEL_TITLES = {"mobilenetv2": "MobileNetV2", "resnet18": "ResNet-18"}
# In the figure that compares models, not variants: two colours of the set checked above.
MODEL_COLOURS = {"mobilenetv2": "#2a78d6", "resnet18": "#eb6834"}
VALIDATION_PATH = REPO_ROOT / "experiments" / "predictor" / "validation.csv"
VALIDATION_FIGURE = REPO_ROOT / "figures" / "predictor_validation"
MAIN_DIR = REPO_ROOT / "experiments" / "main"
FIGURE_DIR = REPO_ROOT / "figures"
# A second cue next to the colour, because six lines share a panel.
VARIANT_MARKERS = dict(zip(VARIANT_COLOURS, "osD^vP", strict=True))
# What gave the answer, in the timelines: name, colour. A set of three from the checked colours.
ANSWERS = {
    "edge": "#1baf7a",
    "exit on the device": "#2a78d6",
    "whole model on the device": "#eb6834",
}
MAIN_STATISTICS = (
    ("within_target", "Within target (%)"),
    ("p95_ms", "95th percentile (ms)"),
    ("accuracy_gain", "Accuracy against local (points)"),
)
VARIANT_SHIFT = 1.03  # variants are drawn side by side on the bandwidth axis: ratio of neighbours
SETTLE_S = 5.0  # what counts as "right after" an event in the table of phases
ERROR_TARGET = 0.15  # PLAN.md Phase 4: median error of the predictor under 15%
VALIDATED = (("mean", "Mean"), ("p95", "95th percentile"))
BAND_ALPHA = 0.5
LATENCY_TICKS = (10, 20, 50, 100, 200, 500, 1000, 2000, 5000)  # ms, on a logarithmic axis
STATISTICS = (("median", "Median latency (ms)"), ("p95", "95th-percentile latency (ms)"))

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
LINE_WIDTH = 2.0
MARKER_SIZE = 7.5  # points
RING_WIDTH = 1.5  # points, in the surface colour around a marker
WHISKER_WIDTH = 1.0
FADED = 0.35  # opacity of a line segment that leads to an overloaded cell
PANEL_SIZE = (4.6, 3.1)  # inches, width and height of one panel
FIGURE_DPI = 200
LABEL_SIZE = 8
LABEL_OFFSET = 7  # points from the last marker to its label
LABEL_ROOM = 2.6  # the x axis extends to this multiple of the highest bandwidth, for the labels
LABEL_MIN_RATIO = 1.3  # two line ends closer than this factor get no labels: they would collide
OVERLOADED_NOTE = "hollow: cannot keep up with the arrivals; its 95th percentile is not shown"


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile: the smallest value with at least `fraction` of the data <= it."""
    ordered = sorted(values)
    return ordered[max(math.ceil(fraction * len(ordered)), 1) - 1]


def load_runs(results_dir: Path) -> pd.DataFrame:
    """All requests of the finished runs in `results_dir`, one row each.

    To the columns of the CSVs it adds, from each run's JSON record: model, trace, rate_mbit,
    delay_ms, repeat, rate_hz (requests per second; missing for back to back), n_blocks,
    jpeg_quality, devices (how many), target_ms (of the SLA, missing without one) and rtt_est_ms
    (the median of the device's RTT estimates over the run).
    """
    runs = []
    for csv_path in sorted(results_dir.glob("*_r*.csv")):
        record = json.loads(csv_path.with_suffix(".json").read_text())
        requests = pd.read_csv(csv_path)
        requests["model"] = record["config"]["model"]
        requests["trace"] = record["trace"]["name"]
        requests["rate_mbit"] = float(record["trace"]["rate_mbit"])
        requests["repeat"] = record["repeat"]
        requests["rate_hz"] = record["config"]["rate_hz"]
        requests["n_blocks"] = record["blocks"][0]["n_blocks"]
        requests["delay_ms"] = float(record["trace"]["delay_ms"])
        requests["jpeg_quality"] = record["config"].get("jpeg_quality")
        requests["devices"] = len(record["config"].get("devices", ["device-1"]))
        requests["target_ms"] = (record["config"].get("sla") or {}).get("target_ms", math.nan)
        # The device's RTT estimate has no column in the CSV; each block's record has it.
        estimates = [block.get("link", {}).get("rtt_ms") for block in record["blocks"]]
        estimates = [value for value in estimates if value is not None]
        requests["rtt_est_ms"] = pd.Series(estimates).median() if estimates else math.nan
        runs.append(requests)
    if not runs:
        raise FileNotFoundError(f"no runs in {results_dir}")
    return pd.concat(runs, ignore_index=True)


def summarise(requests: pd.DataFrame) -> pd.DataFrame:
    """One row per model, bandwidth and variant; see the module docstring for the statistics.

    Times are in ms, accuracy in percent, kb_sent in KB per request (1 KB = 1024 bytes).
    `within_target` is the percentage of requests answered within the SLA's target, and
    `exit_share` the percentage answered by an exit. `accuracy_gain` is the accuracy minus that of
    `local` in the same repeat, in points: both served the same images, while another bandwidth or
    repeat has other images, so the accuracies themselves vary by a few points for that alone.
    `fallbacks` counts requests that needed the edge and were finished on the device.
    """
    rows = []
    of_local = requests[requests["variant"] == "local"]
    same_images = ["model", "devices", "trace", "repeat"]
    local_accuracy = of_local.groupby(same_images)["correct"].mean()
    keys = ["model", "devices", "trace", "rate_mbit", "variant"]
    for (model, devices, trace, rate_mbit, variant), cell in requests.groupby(keys):
        target_ms = cell["target_ms"].iloc[0]
        met = (PERCENT * (cell["latency_ms"] <= target_ms)).groupby(cell["repeat"]).mean()
        right = (PERCENT * cell["correct"]).groupby(cell["repeat"]).mean()
        gains = pd.Series(
            {
                repeat: value
                - PERCENT * local_accuracy.get((model, devices, trace, repeat), math.nan)
                for repeat, value in right.items()
            }
        )
        if pd.isna(target_ms):
            met = met * math.nan
        by_repeat = cell.groupby("repeat")["latency_ms"]
        medians = by_repeat.median()
        p95s = by_repeat.apply(lambda latencies: percentile(latencies.tolist(), P95))
        service = (cell["latency_ms"] - cell["wait_ms"]).groupby(cell["repeat"])
        at_edge = cell["edge_queue_ms"] + cell["edge_compute_ms"]  # missing without an answer
        on_network = cell["rpc_ms"] - at_edge
        rate_hz = cell["rate_hz"].iloc[0]
        utilisation = service.mean().mean() * rate_hz / MS_PER_S if pd.notna(rate_hz) else math.nan
        rows.append(
            {
                "model": model,
                "devices": devices,
                "trace": trace,
                "rate_mbit": rate_mbit,
                "rate_hz": rate_hz,
                "variant": variant,
                "repeats": len(medians),
                "requests": len(cell),
                "median_ms": medians.mean(),
                "median_min_ms": medians.min(),
                "median_max_ms": medians.max(),
                "p95_ms": p95s.mean(),
                "p95_min_ms": p95s.min(),
                "p95_max_ms": p95s.max(),
                "service_ms": service.median().mean(),
                "device_ms": cell.groupby("repeat")["device_ms"].median().mean(),
                "network_ms": on_network.groupby(cell["repeat"]).median().mean(),
                "edge_ms": at_edge.groupby(cell["repeat"]).median().mean(),
                "utilisation": utilisation,
                "overloaded": bool(utilisation > 1),
                "within_target": met.mean(),
                "within_target_min": met.min(),
                "within_target_max": met.max(),
                "accuracy": PERCENT * cell["correct"].mean(),
                "accuracy_gain": gains.mean(),
                "accuracy_gain_min": gains.min(),
                "accuracy_gain_max": gains.max(),
                "exit_share": PERCENT * cell["exited_on_device"].mean(),
                "kb_sent": cell["bytes_sent"].mean() / BYTES_PER_KB,
                "fallbacks": int(((cell["edge_up"] == 0) & (cell["k"] < cell["n_blocks"])).sum()),
            }
        )
    variants = list(VARIANT_COLOURS)
    models = list(MODEL_TITLES)
    rows.sort(
        key=lambda row: (
            models.index(row["model"]),
            row["devices"],
            row["rate_mbit"],
            variants.index(row["variant"]) if row["variant"] in variants else len(variants),
        )
    )
    return pd.DataFrame(rows)


def validate(requests: pd.DataFrame, profiles: dict[str, Profiles]) -> pd.DataFrame:
    """Measured against predicted latency: one row per model, bandwidth and plan (k, tau).

    Measured is the service time, the latency without the time a request waited for the device,
    because that is what the predictor predicts: its mean and its 95th percentile per repeat,
    averaged over the repeats. Predicted comes twice. `predicted_*` is from the link as the
    trace set it (rate and delay), which tests the model alone; `est_*` is from what the device
    itself estimated (the median of its bandwidth estimates over the cell, and of its RTT
    estimates), which is what a scheduler on the device would get. Errors are
    (predicted - measured) / measured in percent, so a positive error is a prediction on the slow
    side. `exit_share` is the share of requests an exit answered, `predicted_exit_share` is
    1 - P_continue of the exit profile; accuracies in percent, measured on the split of the run
    and predicted from the validation split.

    A cell is `compared` unless it is overloaded (see the module docstring: without pauses
    between requests the device is not in the state the profiles were taken in) or had
    fallbacks.
    """
    rows = []
    keys = ["model", "trace", "rate_mbit", "variant", "k", "tau"]
    for (model, trace, rate_mbit, variant, k, tau), cell in requests.groupby(keys):
        service = (cell["latency_ms"] - cell["wait_ms"]).groupby(cell["repeat"])
        mean_ms = service.mean().mean()
        p95_ms = service.apply(lambda times: percentile(times.tolist(), P95)).mean()
        rate_hz = cell["rate_hz"].iloc[0]
        utilisation = mean_ms * rate_hz / MS_PER_S if pd.notna(rate_hz) else math.nan
        fallbacks = int(((cell["edge_up"] == 0) & (cell["k"] < cell["n_blocks"])).sum())
        quality = cell["jpeg_quality"].iloc[0]
        jpeg_quality = int(quality) if variant == "offload_jpeg" else None

        def predicted(bw_mbps: float, rtt_ms: float, k=k, tau=tau, model=model, q=jpeg_quality):
            if pd.isna(bw_mbps) or pd.isna(rtt_ms):
                return None
            return predict(profiles[model], int(k), float(tau), Link(bw_mbps, rtt_ms), q)

        ideal = predicted(rate_mbit, cell["delay_ms"].iloc[0])
        bw_est, rtt_est = cell["bw_est_mbps"].median(), cell["rtt_est_ms"].median()
        estimated = predicted(bw_est, rtt_est)
        rows.append(
            {
                "model": model,
                "trace": trace,
                "rate_mbit": rate_mbit,
                "variant": variant,
                "k": int(k),
                "tau": float(tau),
                "repeats": cell["repeat"].nunique(),
                "requests": len(cell),
                "mean_ms": mean_ms,
                "predicted_mean_ms": ideal.mean_ms,
                "mean_error_pct": PERCENT * (ideal.mean_ms - mean_ms) / mean_ms,
                "p95_ms": p95_ms,
                "predicted_p95_ms": ideal.p95_ms,
                "p95_error_pct": PERCENT * (ideal.p95_ms - p95_ms) / p95_ms,
                "exit_share": PERCENT * cell["exited_on_device"].mean(),
                "predicted_exit_share": PERCENT * (1 - ideal.p_continue),
                "accuracy": PERCENT * cell["correct"].mean(),
                "predicted_accuracy": PERCENT * ideal.accuracy,
                "bw_est_mbps": bw_est,
                "rtt_est_ms": rtt_est,
                "est_mean_ms": estimated.mean_ms if estimated else math.nan,
                "est_p95_ms": estimated.p95_ms if estimated else math.nan,
                "utilisation": utilisation,
                "overloaded": bool(utilisation > 1),
                "fallbacks": fallbacks,
                "compared": not utilisation > 1 and fallbacks == 0,
            }
        )
    models = list(MODEL_TITLES)
    rows.sort(key=lambda row: (models.index(row["model"]), row["rate_mbit"], row["k"], row["tau"]))
    return pd.DataFrame(rows)


def error_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per model, over the compared cells of `validate`: the median of the absolute error of the
    mean and of the p95 in percent, for both kinds of prediction, and how many cells lie within
    ERROR_TARGET."""
    rows = []
    for model, cells in table[table["compared"]].groupby("model", sort=False):
        of_model = int((table["model"] == model).sum())
        row = {"model": model, "cells": len(cells), "left_out": of_model - len(cells)}
        for statistic, _ in VALIDATED:
            measured = cells[f"{statistic}_ms"]
            for source, column in (("predicted", "predicted"), ("est", "from_estimates")):
                error = (cells[f"{source}_{statistic}_ms"] - measured).abs() / measured
                row[f"{statistic}_{column}_median_error_pct"] = PERCENT * error.median()
                row[f"{statistic}_{column}_within_target"] = int((error <= ERROR_TARGET).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _plain(value: float, _position: int) -> str:
    """A tick label without exponent: 100, 1,000, 0.5."""
    return f"{value:,.0f}" if value >= 1 else f"{value:g}"


def _draw_panel(axes: plt.Axes, cells: pd.DataFrame, statistic: str, rates: list[float]) -> None:
    """One panel: a line per variant over bandwidth, whiskers for the spread of the repeats.

    `rates` are the bandwidths (Mbit/s) of the whole figure, in rising order. They set the ticks
    and the limits of the x axis: the panels share that axis, so every panel must ask for the
    same ones, also when its own model was run at fewer bandwidths.
    """
    ends = {}
    for variant, colour in VARIANT_COLOURS.items():
        line = cells[cells["variant"] == variant].sort_values("rate_mbit")
        if line.empty:
            continue
        x, y = line["rate_mbit"], line[f"{statistic}_ms"]
        # A segment that ends in an overloaded cell is faded: that end is not a level.
        points = zip(x, y, line["overloaded"], strict=True)
        for (x0, y0, lost0), (x1, y1, lost1) in itertools.pairwise(points):
            axes.plot(
                [x0, x1],
                [y0, y1],
                color=colour,
                linewidth=LINE_WIDTH,
                alpha=FADED if lost0 or lost1 else 1.0,
                solid_capstyle="round",
                zorder=2,
            )
        axes.vlines(
            x,
            line[f"{statistic}_min_ms"],
            line[f"{statistic}_max_ms"],
            color=colour,
            linewidth=WHISKER_WIDTH,
            zorder=2,
        )
        kept, lost = ~line["overloaded"], line["overloaded"]
        axes.plot(
            x[kept],
            y[kept],
            linestyle="none",
            marker="o",
            markersize=MARKER_SIZE,
            color=colour,
            markeredgecolor=SURFACE,
            markeredgewidth=RING_WIDTH,
            zorder=3,
        )
        axes.plot(
            x[lost],
            y[lost],
            linestyle="none",
            marker="o",
            markersize=MARKER_SIZE - RING_WIDTH,
            markerfacecolor=SURFACE,
            markeredgecolor=colour,
            markeredgewidth=LINE_WIDTH,
            zorder=3,
        )
        ends[variant] = (x.iloc[-1], y.iloc[-1])

    # Name each line at its end, unless two ends are so close that the names would overlap.
    heights = sorted(y for _, y in ends.values())
    apart = all(b / a >= LABEL_MIN_RATIO for a, b in zip(heights, heights[1:], strict=False))
    if apart:
        for variant, (x, y) in ends.items():
            axes.annotate(
                variant,
                (x, y),
                xytext=(LABEL_OFFSET, 0),
                textcoords="offset points",
                va="center",
                fontsize=LABEL_SIZE,
                color=INK_SECONDARY,
            )

    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xticks(rates)
    axes.set_xlim(rates[0] / 1.25, rates[-1] * LABEL_ROOM)
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axes.xaxis.set_minor_locator(NullLocator())
    axes.yaxis.set_major_formatter(FuncFormatter(_plain))
    axes.yaxis.set_minor_locator(NullLocator())
    axes.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    axes.set_axisbelow(True)
    axes.set_facecolor(SURFACE)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=INK_MUTED, labelsize=LABEL_SIZE, length=3)


def plot_baselines(summary: pd.DataFrame, path: Path) -> None:
    """Draw latency against bandwidth, one line per variant, and save the figure to `path`.

    One column of panels per model; the upper row shows the median, the lower row the 95th
    percentile. Both axes are logarithmic and all panels share them. A whisker spans the lowest
    and highest repeat. Hollow markers are cells flagged as overloaded.
    """
    models = [model for model in MODEL_TITLES if model in set(summary["model"])]
    rates = sorted(summary["rate_mbit"].unique())
    width, height = PANEL_SIZE
    figure, grid = plt.subplots(
        len(STATISTICS),
        len(models),
        figsize=(width * len(models), height * len(STATISTICS)),
        sharex=True,
        sharey=True,
        squeeze=False,
        facecolor=SURFACE,
    )
    for column, model in enumerate(models):
        cells = summary[summary["model"] == model]
        rate_hz = cells["rate_hz"].iloc[0]
        title = MODEL_TITLES[model]
        if pd.notna(rate_hz):
            title += f", {rate_hz:g} requests per second"
        for row, (statistic, label) in enumerate(STATISTICS):
            axes = grid[row][column]
            _draw_panel(axes, cells, statistic, rates)
            if row == 0:
                axes.set_title(title, fontsize=10, color=INK, loc="left")
            if row == len(STATISTICS) - 1:
                axes.set_xlabel("Bandwidth (Mbit/s)", fontsize=9, color=INK_SECONDARY)
            if column == 0:
                axes.set_ylabel(label, fontsize=9, color=INK_SECONDARY)

    present = [variant for variant in VARIANT_COLOURS if variant in set(summary["variant"])]
    handles = [
        Line2D(
            [],
            [],
            color=VARIANT_COLOURS[variant],
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=MARKER_SIZE,
            markeredgecolor=SURFACE,
            markeredgewidth=RING_WIDTH,
            label=variant,
        )
        for variant in present
    ]
    if summary["overloaded"].any():
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=MARKER_SIZE - RING_WIDTH,
                markerfacecolor=SURFACE,
                markeredgecolor=INK_MUTED,
                markeredgewidth=LINE_WIDTH,
                label=OVERLOADED_NOTE,
            )
        )
    figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        ncols=len(handles),
        frameon=False,
        fontsize=LABEL_SIZE,
        labelcolor=INK_SECONDARY,
        columnspacing=1.4,
        handletextpad=0.5,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=FIGURE_DPI, facecolor=SURFACE)
    plt.close(figure)


def plot_validation(table: pd.DataFrame, path: Path) -> None:
    """Draw predicted against measured latency, one point per cell, and save the figure.

    Left the mean, right the 95th percentile, both axes logarithmic. Points on the diagonal are
    predicted exactly; the band around it is ERROR_TARGET on either side. Hollow points are the
    cells left out of the error (overloaded, or with fallbacks).
    """
    models = [model for model in MODEL_TITLES if model in set(table["model"])]
    width, height = PANEL_SIZE
    figure, panels = plt.subplots(
        1, len(VALIDATED), figsize=(width * len(VALIDATED), height * 1.25), facecolor=SURFACE
    )
    for axes, (statistic, title) in zip(panels, VALIDATED, strict=True):
        measured, predicted = table[f"{statistic}_ms"], table[f"predicted_{statistic}_ms"]
        low = min(measured.min(), predicted.min()) / 1.3
        high = max(measured.max(), predicted.max()) * 1.3
        axes.set_facecolor(SURFACE)
        axes.fill_between(
            [low, high],
            [low * (1 - ERROR_TARGET), high * (1 - ERROR_TARGET)],
            [low * (1 + ERROR_TARGET), high * (1 + ERROR_TARGET)],
            color=GRID,
            alpha=BAND_ALPHA,
            linewidth=0,
            zorder=1,
        )
        axes.plot([low, high], [low, high], color=AXIS, linewidth=WHISKER_WIDTH, zorder=2)
        for model in models:
            cells = table[table["model"] == model]
            for compared, face in ((True, MODEL_COLOURS[model]), (False, SURFACE)):
                shown = cells[cells["compared"] == compared]
                axes.scatter(
                    shown[f"{statistic}_ms"],
                    shown[f"predicted_{statistic}_ms"],
                    s=MARKER_SIZE**2 * 0.6,
                    facecolor=face,
                    edgecolor=SURFACE if compared else MODEL_COLOURS[model],
                    linewidth=RING_WIDTH if compared else LINE_WIDTH * 0.6,
                    zorder=3,
                )
        axes.set_xscale("log")
        axes.set_yscale("log")
        axes.set_xlim(low, high)
        axes.set_ylim(low, high)
        ticks = [tick for tick in LATENCY_TICKS if low <= tick <= high]
        for axis in (axes.xaxis, axes.yaxis):
            axis.set_ticks(ticks)
            axis.set_major_formatter(FuncFormatter(_plain))
            axis.set_minor_locator(NullLocator())
        axes.grid(True, color=GRID, linewidth=0.6, zorder=0)
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axes.spines[side].set_color(AXIS)
        axes.tick_params(colors=INK_MUTED, labelsize=LABEL_SIZE, length=3)
        axes.set_title(f"{title} latency", fontsize=10, color=INK, loc="left")
        axes.set_xlabel("Measured (ms)", fontsize=9, color=INK_SECONDARY)
        axes.set_ylabel("Predicted (ms)", fontsize=9, color=INK_SECONDARY)

    def marker(colour: str, filled: bool, label: str) -> Line2D:
        return Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            markersize=MARKER_SIZE * 0.8,
            markerfacecolor=colour if filled else SURFACE,
            markeredgecolor=colour,
            label=label,
        )

    handles = [marker(MODEL_COLOURS[model], True, MODEL_TITLES[model]) for model in models]
    if not table["compared"].all():
        handles.append(marker(INK_MUTED, False, "left out: overloaded or fallback"))
    handles.append(
        Line2D([], [], color=GRID, linewidth=6, label=f"within {ERROR_TARGET:.0%} of measured")
    )
    figure.legend(
        handles=handles,
        loc="upper center",
        ncols=len(handles),
        frameon=False,
        fontsize=LABEL_SIZE,
        labelcolor=INK_SECONDARY,
        columnspacing=1.4,
        handletextpad=0.5,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=FIGURE_DPI, facecolor=SURFACE)
    plt.close(figure)


def _style(axes: plt.Axes) -> None:
    """Recessive grid and axes, as in every figure of the project."""
    axes.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    axes.set_axisbelow(True)
    axes.set_facecolor(SURFACE)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=INK_MUTED, labelsize=LABEL_SIZE, length=3)


def _save(figure: plt.Figure, path: Path) -> None:
    """Write `figure` to `path` as .png and .pdf."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        figure.savefig(path.with_suffix(suffix), dpi=FIGURE_DPI, facecolor=SURFACE)
    plt.close(figure)


def _log_ticks(axes: plt.Axes) -> None:
    """Label a logarithmic y axis: powers of ten, and values between them if it spans few."""
    low, high = axes.get_ylim()
    between = (1, 2, 3, 5) if high / low < WIDE_AXIS else (1,)
    axes.yaxis.set_major_locator(LogLocator(subs=between))
    axes.yaxis.set_major_formatter(FuncFormatter(_plain))
    axes.yaxis.set_minor_locator(NullLocator())


def _target_line(axes: plt.Axes, target_ms: float) -> None:
    """Draw the SLA's target as a dashed line with its name at the right end."""
    axes.axhline(target_ms, color=INK_MUTED, linewidth=1, dashes=(4, 3))
    axes.annotate(
        "target",
        (1, target_ms),
        xycoords=("axes fraction", "data"),
        xytext=(3, 0),
        textcoords="offset points",
        va="center",
        fontsize=LABEL_SIZE,
        color=INK_MUTED,
        annotation_clip=False,
    )


def plot_main(summary: pd.DataFrame, path: Path, statistics: tuple[tuple[str, str], ...]) -> None:
    """Draw `statistics` (column of the summary, label) against bandwidth and save the figure.

    One row of panels per statistic, one column per number of devices, one line per variant.
    Whiskers span the repeats where the summary has `<column>_min` and `_max`. Hollow markers are
    overloaded cells; an overloaded p95 is left out, because it only says how long the run was.
    Variants are shifted a little along the bandwidth axis, so that equal values stay visible.
    """
    counts = sorted(summary["devices"].unique())
    rates = sorted(summary["rate_mbit"].unique())
    figure, grid = plt.subplots(
        len(statistics),
        len(counts),
        figsize=(4.4 * len(counts), 2.3 * len(statistics) + 0.7),
        sharex=True,
        sharey="row",
        squeeze=False,
        facecolor=SURFACE,
    )
    for column, count in enumerate(counts):
        cells = summary[summary["devices"] == count]
        for row, (statistic, label) in enumerate(statistics):
            axes = grid[row][column]
            stem = statistic.removesuffix("_ms")
            unit = statistic[len(stem) :]
            for place, (variant, colour) in enumerate(VARIANT_COLOURS.items()):
                line = cells[cells["variant"] == variant].sort_values("rate_mbit")
                if statistic == "p95_ms":
                    line = line[~line["overloaded"]]
                if line.empty:
                    continue
                x, y, lost = line["rate_mbit"], line[statistic], line["overloaded"]
                x = x * VARIANT_SHIFT ** (place - (len(VARIANT_COLOURS) - 1) / 2)
                axes.plot(x, y, color=colour, linewidth=LINE_WIDTH, zorder=2)
                if f"{stem}_min{unit}" in line:
                    low, high = line[f"{stem}_min{unit}"], line[f"{stem}_max{unit}"]
                    axes.vlines(x, low, high, color=colour, linewidth=WHISKER_WIDTH, zorder=2)
                for mask, face, edge in ((~lost, colour, SURFACE), (lost, SURFACE, colour)):
                    axes.plot(
                        x[mask],
                        y[mask],
                        linestyle="none",
                        marker=VARIANT_MARKERS[variant],
                        markersize=MARKER_SIZE,
                        markerfacecolor=face,
                        markeredgecolor=edge,
                        markeredgewidth=RING_WIDTH,
                        zorder=3,
                    )
            if statistic == "p95_ms":
                _target_line(axes, cells["target_ms"].iloc[0])
                axes.set_yscale("log")
                _log_ticks(axes)
            axes.set_xscale("log")
            axes.set_xticks(rates)
            axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            axes.xaxis.set_minor_locator(NullLocator())
            _style(axes)
            if row == 0:
                title = f"{count} device{'s' if count > 1 else ''}"
                axes.set_title(title, fontsize=10, color=INK, loc="left")
            if row == len(statistics) - 1:
                axes.set_xlabel("Bandwidth per device (Mbit/s)", fontsize=9, color=INK_SECONDARY)
            if column == 0:
                axes.set_ylabel(label, fontsize=9, color=INK_SECONDARY)
    handles = [
        Line2D(
            [],
            [],
            color=colour,
            linewidth=LINE_WIDTH,
            marker=VARIANT_MARKERS[variant],
            markersize=MARKER_SIZE,
            markeredgecolor=SURFACE,
            label=variant,
        )
        for variant, colour in VARIANT_COLOURS.items()
        if variant in set(summary["variant"])
    ]
    if summary["overloaded"].any():
        hollow = {"markerfacecolor": SURFACE, "markeredgecolor": INK_MUTED, "linestyle": "none"}
        handles.append(Line2D([], [], marker="o", label=OVERLOADED_NOTE, **hollow))
    figure.legend(
        handles=handles,
        loc="upper left",
        ncols=4,
        frameon=False,
        fontsize=LABEL_SIZE,
        labelcolor=INK_SECONDARY,
    )
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.55 / figure.get_figheight()))
    _save(figure, path)


def load_timeline(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The requests and the events of runs whose blocks replay something.

    To the columns of the CSVs the requests get repeat, target_ms, n_blocks, `t_s` (when the
    request was due, in s from the first request of its block) and `answer` (a key of ANSWERS).
    The events have repeat, variant, event, and `began_s` and `done_s` on the same clock. Every
    variant must have one block per run.
    """
    requests, events = [], []
    for csv_path in sorted(results_dir.glob("*_r*.csv")):
        record = json.loads(csv_path.with_suffix(".json").read_text())
        run = pd.read_csv(csv_path)
        repeat = record["repeat"]
        run["repeat"] = repeat
        run["target_ms"] = record["config"]["sla"]["target_ms"]
        run["n_blocks"] = record["blocks"][0]["n_blocks"]
        starts = run.groupby("variant")["timestamp"].min()
        run["t_s"] = run["timestamp"] - run["variant"].map(starts)
        requests.append(run)
        for block in record["blocks"]:
            if block["round"] is None:
                continue
            if block["round"] > 0:
                raise ValueError(f"{csv_path}: a timeline needs one block per variant and run")
            start = starts[block["variant"]]
            events += [
                {
                    "repeat": repeat,
                    "variant": block["variant"],
                    "event": event["event"],
                    "began_s": event["began"] - start,
                    "done_s": event["done"] - start,
                }
                for event in block["events"]
            ]
    if not requests:
        raise FileNotFoundError(f"no runs in {results_dir}")
    table = pd.concat(requests, ignore_index=True)
    table["answer"] = "whole model on the device"
    table.loc[table["exited_on_device"] == 1, "answer"] = "exit on the device"
    table.loc[table["edge_compute_ms"].notna(), "answer"] = "edge"
    return table, pd.DataFrame(events)


def phases(requests: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """What each variant did between the events, one row per phase, over all repeats.

    A phase runs from the beginning of one event (or the start) to that of the next; a request
    belongs to the phase in which it was due. `reaction_s` is the mean time from the beginning of
    the event until the device started on the first request with another plan (k, tau) than the
    one before the event, and `edge_again_s` until it started on the first request that the edge
    answered, if it did not answer the last one before the event; both are missing in repeats, or
    phases, where that did not happen. After "edge start" they include `event_s`, the time until
    the edge had loaded its models and served. `within_target_first` covers only the first
    SETTLE_S seconds of a phase, after "edge start" those from when the edge served again.
    Latencies are taken per repeat and averaged, as in the other tables.
    """
    rows = []
    for variant, of_variant in requests.groupby("variant", sort=False):
        mine = events[events["variant"] == variant]
        names = ["start", *mine[mine["repeat"] == mine["repeat"].min()]["event"]]
        for number, name in enumerate(names):
            parts, reactions, returns = [], [], []
            took = (mine["done_s"] - mine["began_s"])[mine["event"] == name]
            for repeat, run in of_variant.groupby("repeat"):
                own = mine[mine["repeat"] == repeat]
                begins = [0.0, *own["began_s"], math.inf]
                part = run[(run["t_s"] >= begins[number]) & (run["t_s"] < begins[number + 1])]
                ready = own["done_s"].iloc[number - 1] if name == "edge start" else begins[number]
                parts.append(part.assign(since_s=part["t_s"] - ready))
                begun_s = run["t_s"] + run["wait_ms"] / MS_PER_S - begins[number]
                before = run[begun_s < 0]
                now = (begun_s >= 0) & (begun_s < begins[number + 1] - begins[number])
                if number and not before.empty:
                    k, tau = before.iloc[-1][["k", "tau"]]
                    other = (run["k"] != k) | (run["tau"] != tau)
                    reactions += list(begun_s[now & other].head(1))
                    if before.iloc[-1]["answer"] != "edge":
                        returns += list(begun_s[now & (run["answer"] == "edge")].head(1))
            cell = pd.concat(parts)
            met = cell["latency_ms"] <= cell["target_ms"]
            soon = cell["since_s"].between(0, SETTLE_S)
            latencies = [part["latency_ms"] for part in parts]
            rows.append(
                {
                    "variant": variant,
                    "phase": number,
                    "from": name,
                    "event_s": took.mean(),
                    "requests": len(cell),
                    "median_ms": pd.Series([part.median() for part in latencies]).mean(),
                    "p95_ms": pd.Series([percentile(p.tolist(), P95) for p in latencies]).mean(),
                    "within_target": PERCENT * met.mean(),
                    "within_target_first": PERCENT * met[soon].mean(),
                    "accuracy": PERCENT * cell["correct"].mean(),
                    "edge_share": PERCENT * (cell["answer"] == "edge").mean(),
                    "reaction_s": pd.Series(reactions, dtype=float).mean(),
                    "reaction_max_s": pd.Series(reactions, dtype=float).max(),
                    "edge_again_s": pd.Series(returns, dtype=float).mean(),
                }
            )
    return pd.DataFrame(rows)


def plot_timeline(requests: pd.DataFrame, events: pd.DataFrame, path: Path) -> None:
    """Draw every request of the first repeat over the time of its block, and save the figure.

    One panel per variant: latency, coloured by what gave the answer, with the SLA's target
    dashed. An event is a vertical line where it began, shaded until it was done. The last panel
    is joint's bandwidth estimate, with a gap while the edge was down and nothing was measured.
    """
    repeats = requests["repeat"].nunique()
    first = requests["repeat"].min()
    requests, events = requests[requests["repeat"] == first], events[events["repeat"] == first]
    variants = [name for name in VARIANT_COLOURS if name in set(requests["variant"])]
    figure, grid = plt.subplots(
        len(variants) + 1,
        1,
        figsize=(7.6, 1.25 * (len(variants) + 1) + 0.9),
        sharex=True,
        squeeze=False,
        facecolor=SURFACE,
    )
    panels = [row[0] for row in grid]
    low, high = requests["latency_ms"].min() / 1.3, requests["latency_ms"].max() * 1.3
    for axes, variant in zip(panels, [*variants, "joint"], strict=True):
        run = requests[requests["variant"] == variant]
        for _, event in events[events["variant"] == variant].iterrows():
            axes.axvspan(event["began_s"], event["done_s"], color=GRID, linewidth=0, zorder=0)
            axes.axvline(event["began_s"], color=AXIS, linewidth=1, zorder=1)
        _style(axes)
        axes.set_yscale("log")
        if axes is panels[-1]:
            estimate = run["bw_est_mbps"].where(run["edge_up"] == 1)
            axes.plot(run["t_s"], estimate, color=INK_SECONDARY, linewidth=LINE_WIDTH)
            bottom, top = axes.get_ylim()
            if top / bottom < NARROW_AXIS:  # a steady link should look steady
                middle = (bottom * top) ** 0.5
                axes.set_ylim(middle / NARROW_AXIS**0.5, middle * NARROW_AXIS**0.5)
            _log_ticks(axes)
            axes.set_title("joint: bandwidth estimate", fontsize=9, color=INK, loc="left")
            axes.set_ylabel("Mbit/s", fontsize=LABEL_SIZE, color=INK_SECONDARY)
            continue
        axes.set_ylim(low, high)
        _log_ticks(axes)
        _target_line(axes, run["target_ms"].iloc[0])
        for answer, colour in ANSWERS.items():
            some = run[run["answer"] == answer]
            axes.scatter(some["t_s"], some["latency_ms"], s=7, color=colour, linewidth=0, zorder=3)
        axes.set_title(variant, fontsize=9, color=INK, loc="left")
        axes.set_ylabel("Latency (ms)", fontsize=LABEL_SIZE, color=INK_SECONDARY)
    for _, event in events[events["variant"] == variants[0]].iterrows():
        panels[0].annotate(
            event["event"],
            (event["began_s"], 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=LABEL_SIZE,
            color=INK_SECONDARY,
        )
    label = f"Time in the block (s), first of {repeats} repeats"
    panels[-1].set_xlabel(label, fontsize=9, color=INK_SECONDARY)
    handles = [
        Line2D([], [], linestyle="none", marker="o", color=colour, label=f"answered by: {answer}")
        for answer, colour in ANSWERS.items()
    ]
    figure.legend(
        handles=handles,
        loc="upper left",
        ncols=len(handles),
        frameon=False,
        fontsize=LABEL_SIZE,
        labelcolor=INK_SECONDARY,
    )
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.3 / figure.get_figheight()))
    _save(figure, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "what", choices=("summary", "baselines", "predictor", "main", "step", "outage")
    )
    parser.add_argument("results", type=Path, nargs="+", help="folders under results/")
    args = parser.parse_args()

    if args.what in ("step", "outage"):
        timeline, events = load_timeline(args.results[0])
        table = phases(timeline, events).round(SUMMARY_DECIMALS)
        print(table.to_string(index=False))
        MAIN_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(MAIN_DIR / f"{args.what}_phases.csv", index=False)
        plot_timeline(timeline, events, FIGURE_DIR / f"{args.what}_timeline")
        return
    requests = pd.concat([load_runs(folder) for folder in args.results], ignore_index=True)
    if args.what == "predictor":
        profiles = {model: load_profiles(model) for model in requests["model"].unique()}
        table = validate(requests, profiles)
        shown = ["model", "rate_mbit", "variant", "k", "tau", "mean_ms", "predicted_mean_ms"]
        shown += ["mean_error_pct", "p95_ms", "predicted_p95_ms", "p95_error_pct", "exit_share"]
        shown += ["predicted_exit_share", "bw_est_mbps", "compared"]
        print(table[shown].round(1).to_string(index=False))
        print(error_summary(table).round(1).T.to_string(header=False))
        VALIDATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        table.round(SUMMARY_DECIMALS).to_csv(VALIDATION_PATH, index=False)
        for suffix in (".png", ".pdf"):
            plot_validation(table, VALIDATION_FIGURE.with_suffix(suffix))
        print(f"wrote {VALIDATION_PATH} and {VALIDATION_FIGURE}.png, .pdf")
        return
    summary = summarise(requests)
    table = summary.round(SUMMARY_DECIMALS)
    print(table.to_string(index=False))
    if args.what == "main":
        MAIN_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(MAIN_DIR / "summary.csv", index=False)
        summary["target_ms"] = requests["target_ms"].iloc[0]
        plot_main(summary, FIGURE_DIR / "main_sla", MAIN_STATISTICS)
        plot_main(summary, FIGURE_DIR / "main_bytes", (("kb_sent", "KB sent per request"),))
    if args.what == "baselines":
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(SUMMARY_PATH, index=False)
        for suffix in (".png", ".pdf"):
            plot_baselines(summary, FIGURE_PATH.with_suffix(suffix))
        print(f"wrote {SUMMARY_PATH} and {FIGURE_PATH}.png, .pdf")


if __name__ == "__main__":
    main()
