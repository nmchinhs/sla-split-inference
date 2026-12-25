"""Show one device meeting its SLA live in the terminal, while the link and the edge change.

    python scripts/demo.py experiments/configs/demo.yaml

Needs the testbed (`docker compose up -d`) and a terminal of at least 112 x 30 characters. The
scenario is an experiment config with one device, one variant and one trace, plus an
`edge_outage` if the edge is to fail. It is a real run: the requests are served by the agent in
the device container, the link is changed with scripts/netem.sh and the edge with docker stop and
docker start, as in scripts/run_experiment.py. The screen shows every answer as it arrives.
Nothing is written to results/.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_experiment as runner  # noqa: E402

CHART_ROWS = 10
CHART_MAX_MS = 200.0  # a column that is higher is cut and marked
EIGHTHS = " ▁▂▃▄▅▆▇█"
CUT_MARK = "▲"
RECENT = 25  # requests in "last 5 s"
MESSAGES = 6
LABEL_WIDTH = 9  # of the chart's axis

RESET, BOLD, DIM = "\x1b[0m", "\x1b[1m", "\x1b[2m"
EDGE_COLOUR, DEVICE_COLOUR = "\x1b[38;5;75m", "\x1b[38;5;215m"  # blue, orange
GOOD, BAD = "\x1b[38;5;78m", "\x1b[38;5;203m"
ALTERNATE_SCREEN, NORMAL_SCREEN = "\x1b[?1049h\x1b[?25l", "\x1b[?25h\x1b[?1049l"
HOME, CLEAR_LINE, CLEAR_BELOW = "\x1b[H", "\x1b[K", "\x1b[J"


def describe_plan(row: dict, n_blocks: int) -> str:
    """The plan a request was served with, in words."""
    k, tau = row["k"], row["tau"]
    exits = f", leaving at an exit from confidence {tau:g}" if tau < 1 else ""
    if k == 0:
        return "send the image to the edge"
    if k == n_blocks:
        return f"run all {n_blocks} blocks on the device{exits}"
    return f"run blocks 0-{k - 1} on the device{exits}, the rest on the edge"


def seconds(rows: list[dict], rate_hz: float, count: int) -> list[tuple[float, bool] | None]:
    """For each of `count` seconds, the slowest request due in it and whether it used the edge."""
    columns: list[tuple[float, bool] | None] = [None] * count
    for i, row in enumerate(rows):
        second = int(i / rate_hz)
        if second < count and (columns[second] is None or row["latency_ms"] > columns[second][0]):
            columns[second] = (row["latency_ms"], bool(row["edge_up"]) and row["bytes_sent"] > 0)
    return columns


def chart(columns: list[tuple[float, bool] | None], target_ms: float) -> list[str]:
    """Bars of `columns`, 0 to CHART_MAX_MS, with a dashed line at the target."""
    step = CHART_MAX_MS / CHART_ROWS
    lines = []
    for level in range(CHART_ROWS - 1, -1, -1):
        low = level * step
        at_target = low < target_ms <= low + step
        text = [f"{low + step:5.0f} ms " if at_target or level == CHART_ROWS - 1 else " " * 9]
        for column in columns:
            if column is None or column[0] <= low:
                text.append(f"{DIM}╌{RESET}" if at_target else " ")
                continue
            latency_ms, used_edge = column
            eighths = min(max(round((latency_ms - low) / step * 8), 1), 8)
            cut = level == CHART_ROWS - 1 and latency_ms > CHART_MAX_MS
            colour = EDGE_COLOUR if used_edge else DEVICE_COLOUR
            text.append(f"{colour}{CUT_MARK if cut else EIGHTHS[eighths]}{RESET}")
        lines.append("".join(text))
    return lines


def screen(
    rows: list[dict],
    messages: list[str],
    link_mbit: float,
    edge: str,
    config: dict,
    n_blocks: int,
) -> list[str]:
    """The lines of the whole screen after the answers in `rows`."""
    target_ms, rate_hz = config["sla"]["target_ms"], config["rate_hz"]
    length_s = int(config["block_requests"] / rate_hz)
    edge_text = f"{GOOD}up{RESET}" if edge == "up" else f"{BAD}{edge.upper()}{RESET}"
    lines = [
        f"{BOLD}SLA-aware split inference with early exit{RESET}   "
        f"{config['model']}, {rate_hz:g} images per second",
        f"Goal: 95% of the answers within {target_ms:g} ms, with the best accuracy possible",
        "",
        f"Link   {BOLD}{link_mbit:g} Mbit/s{RESET}        Edge server   {BOLD}{edge_text}",
    ]
    if rows:
        last, recent = rows[-1], rows[-RECENT:]
        estimate = last["bw_est_mbps"]
        known = "unknown" if estimate is None else f"{estimate:.1f} Mbit/s"
        measured = f"The device measures the link at {known}"
        if not last["edge_up"]:
            measured = f"The device gets no answer from the edge (link before: {known})"
        within = sum(row["latency_ms"] <= target_ms for row in rows) / len(rows)
        within_recent = sum(row["latency_ms"] <= target_ms for row in recent) / len(recent)
        exited = sum(bool(row["exited_on_device"]) for row in recent) / len(recent)
        colour = EDGE_COLOUR if last["k"] < n_blocks else DEVICE_COLOUR
        lines += [
            measured,
            f"Its plan   {colour}{BOLD}{describe_plan(last, n_blocks)}{RESET}"
            f"   {DIM}(k = {last['k']}, tau = {last['tau']:g}){RESET}",
            "",
            f"Last answer {BOLD}{last['latency_ms']:4.0f} ms{RESET}    "
            f"in time: last 5 s {BOLD}{within_recent:4.0%}{RESET}, all {BOLD}{within:4.0%}{RESET}"
            f"    left at an exit {exited:4.0%}",
            f"Answered {len(rows)} of {config['block_requests']}    "
            f"correct {sum(bool(row['correct']) for row in rows) / len(rows):.0%}",
        ]
    else:
        lines += ["Warming up ...", "", "", "", ""]
    lines += ["", f"Slowest answer in each second   {EDGE_COLOUR}█{RESET} used the edge   "]
    lines[-1] += f"{DEVICE_COLOUR}█{RESET} on the device only   ╌ goal"
    lines += chart(seconds(rows, rate_hz, length_s), target_ms)
    ticks = "".join(f"{second:<10d}" for second in range(0, length_s, 10))
    lines += [" " * LABEL_WIDTH + ticks[:length_s] + " s", ""]
    return lines + messages


def draw(lines: list[str]) -> None:
    """Write the screen over the last one, in one go, so that it does not flicker."""
    body = "".join(line + CLEAR_LINE + "\r\n" for line in lines)
    sys.stdout.write(HOME + body + CLEAR_BELOW)
    sys.stdout.flush()


def check(config: dict) -> None:
    """Raise ValueError unless `config` is a scenario that this view can show."""
    single = ("devices", "variants", "traces")
    if any(len(config[key]) != 1 for key in single) or config["rounds"] != 1:
        raise ValueError(f"a demo needs one round and one entry each in {single}")
    if not config.get("sla") or config["rate_hz"] is None or config["block_warmup"]:
        raise ValueError("a demo needs an sla, a rate_hz, and no block_warmup")


def run(config_path: Path) -> None:
    """Play the scenario once and show it."""
    config = runner.load_config(config_path)
    check(config)
    (device,), (trace,) = config["devices"], config["traces"]
    settings = runner.read_trace(runner.TRACE_DIR / f"{trace}.csv")
    labels = runner.LABELS_FILE.format(split=config["split"])
    n_frames = len(np.load(runner.REPO_ROOT / config["frames"] / labels))
    runner.preflight(config)

    rows: list[dict] = []
    messages: deque[str] = deque(maxlen=MESSAGES)
    state = {"link": settings[0]["rate_mbit"], "edge": "up"}
    agent = runner.AgentProcess(device, stderr=subprocess.DEVNULL)
    # The agent reports n with its first reply; until then no row is shown.
    n_blocks = 0
    started = time.time()

    def note(text: str) -> None:
        messages.append(f"{DIM}{time.time() - started:5.1f} s{RESET}  {text}")

    def announced(name: str, act):
        """`act`, with what it does and when it is done shown on the screen."""

        def carry_out() -> None:
            if name == "edge stop":
                state["edge"] = "down"
                note(f"$ docker stop {runner.EDGE}")
            elif name == "edge start":
                state["edge"] = "starting"
                note(f"$ docker start {runner.EDGE}")
            act()
            if name == "edge start":
                state["edge"] = "up"
                note("the edge serves again")
            elif name != "edge stop":
                state["link"] = float(name.split()[1])
                note(f"$ scripts/netem.sh {device} {state['link']:g} 20")

        return carry_out

    events = [
        (at_s, name, announced(name, act))
        for at_s, name, act in runner.block_events(config, settings)
    ]
    sys.stdout.write(ALTERNATE_SCREEN)
    try:
        runner.start_edge()
        runner.netem(device, *runner.setting(settings[0]))
        for block in runner.plan_run(config, 0, trace, n_frames):
            measured = block["round"] is not None
            draw(screen(rows, list(messages), state["link"], state["edge"], config, n_blocks))
            started = time.time()
            with runner.Replay(events if measured else []):
                agent.send(runner.job(config, block) | {"stream": measured})
                while "row" in (reply := agent.receive()):
                    row = reply["row"]
                    if rows and (row["k"], row["tau"]) != (rows[-1]["k"], rows[-1]["tau"]):
                        note(f"new plan: {describe_plan(row, n_blocks)}")
                    rows.append(row)
                    draw(
                        screen(rows, list(messages), state["link"], state["edge"], config, n_blocks)
                    )
            n_blocks = reply["n_blocks"]
        input()  # the last screen stays until Enter is pressed
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        sys.stdout.write(NORMAL_SCREEN)
        for step in (agent.close, lambda: runner.netem(device, "clear"), runner.start_edge):
            try:
                step()
            except (OSError, RuntimeError) as error:
                print(f"cleaning up failed: {error}", file=sys.stderr)
    if rows:
        target_ms = config["sla"]["target_ms"]
        within = sum(row["latency_ms"] <= target_ms for row in rows) / len(rows)
        print(f"{len(rows)} requests answered, {within:.1%} within {target_ms:g} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="YAML file describing the scenario")
    run(parser.parse_args().config)


if __name__ == "__main__":
    main()
