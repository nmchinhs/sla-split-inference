"""Run one experiment config end to end and write one CSV row per request to results/.

    python scripts/run_experiment.py experiments/configs/<name>.yaml [--force] [--repeat N]

Run on the host, with the testbed up (`docker compose up -d --build`) and the machine otherwise
idle. A config names one model, the variants to compare, and a list of bandwidth traces. Every
trace is run `repeats` times; one such run writes

    results/<name>/<trace>_r<repeat>.csv    one row per request (columns: common/logging.py)
    results/<name>/<trace>_r<repeat>.json   the config, the trace, the code version, the blocks

A run whose CSV exists is skipped, so an interrupted experiment continues where it stopped;
`--force` runs everything again, `--repeat N` only the repeat N.

How a run goes. The link of the device is set with scripts/netem.sh. The variants are not run one
after another but in blocks that take turns: in every round each variant serves one block of
requests, and the order rotates from round to round. That way a drift of the laptop's speed over
minutes hits all variants alike. A block has its own arrival clock and starts only when the block
before it has been served completely, so a variant that cannot keep up delays its own requests
and nobody else's. Before the first round `warmup_requests` requests are served and not logged,
and neither are the first `block_warmup` requests of each block. All variants of a round serve
the same frames.

The requests themselves are served by an agent process in the device container
(src/edgeinf/device/client.py), which gets one job per block and returns its rows.

An entry of `variants` is the name of a variant, or a plan written out,

    - {variant: pinned, k: 5, tau: 0.9}

The variants split_only, exit_only and joint are planned on the device (scheduler/joint.py) for the
SLA in `sla`, the fields of LatencyBound (scheduler/sla.py).

A trace with more than one setting, and an `edge_outage` (`stop_s` and `start_s`: when the edge
container is stopped and started again), are replayed from the start of every block, so that every
variant meets the same events at the same time of its block. The warm-up blocks run on the first
setting. The times at which the events really took effect are in the block's record.

With several `devices`, all of them serve the block of the same variant at the same time, each
over its own link and with its own frames; the next block starts when the last one has finished.
Their arrivals are shifted against each other by a random part of the time between two arrivals,
drawn per round and the same for every variant: with equal rates the shift stays as it is for a
whole block, so it decides whether the requests of the devices meet at the edge.

A pinned plan serves every request with that split point and threshold. Pinned plans are for
checking the predictor; in the CSV their variant is `pinned`, and k and tau tell them apart.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml

from edgeinf.common.logging import RequestLog
from edgeinf.data.imagenette import FRAME_SPLITS, LABELS_FILE
from edgeinf.device.client import PINNED, VARIANTS
from edgeinf.models.multi_exit import MODEL_NAMES
from edgeinf.scheduler.joint import SCHEDULED
from edgeinf.scheduler.sla import LatencyBound

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
TRACE_DIR = REPO_ROOT / "experiments" / "traces"
NETEM = REPO_ROOT / "scripts" / "netem.sh"
SOURCE = REPO_ROOT / "src" / "edgeinf"
SOURCE_IN_CONTAINER = "/app/src/edgeinf"
EDGE = "edge"  # name of the edge container
CGROUP_CPU_MAX = "/sys/fs/cgroup/cpu.max"
CPU_IDLE = "/sys/devices/system/cpu/cpu{cpu}/cpuidle"
# The runner keeps to the CPUs of the OS and the edge and never runs on a device's
# (scripts/gen_compose.py, RESERVED_CORES).
RUNNER_CPUS = (0, 1)
EDGE_STOP_GRACE_S = 1  # for docker stop: the outage is to be abrupt
EDGE_READY_S = 60.0  # how long a restarted edge gets to load its models
EDGE_POLL_S = 0.25
# Several devices start a block at agreed times this long after their jobs are sent, which leaves
# them time to load the frames and probe the link.
START_LEAD_S = 0.5
AGENT_EXIT_S = 10.0  # how long the agent gets to stop when the experiment ends

CONFIG_KEYS = {
    "seed",
    "model",
    "checkpoint",
    "frames",
    "split",
    "devices",
    "variants",
    "jpeg_quality",
    "rate_hz",
    "traces",
    "repeats",
    "rounds",
    "block_requests",
    "block_warmup",
    "warmup_requests",
    "rpc_timeout_s",
}
OPTIONAL_KEYS = {"sla", "edge_outage"}
TRACE_FIELDS = ("time_s", "rate_mbit", "delay_ms", "loss_pct")
MAX_LOSS_PCT = 100.0

# Printed by a container or by the host: one hash over the package's source files. Generated gRPC
# stubs are left out, because every image generates its own.
HASH_CODE = """
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
digest = hashlib.sha256()
for path in sorted(root.rglob("*.py")):
    relative = path.relative_to(root).as_posix()
    if not relative.startswith("rpc/"):
        digest.update(relative.encode() + b"\\0" + path.read_bytes() + b"\\0")
print(digest.hexdigest())
"""


# ------------------------------------------------------------------------------ config and traces


def check_config(config: dict) -> None:
    """Raise ValueError unless `config` is a complete experiment config that can be run."""
    if unknown := set(config) - CONFIG_KEYS - OPTIONAL_KEYS:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    if missing := CONFIG_KEYS - set(config):
        raise ValueError(f"missing config keys: {sorted(missing)}")
    if config["model"] not in MODEL_NAMES:
        raise ValueError(f"unknown model {config['model']!r}; expected one of {MODEL_NAMES}")
    variants = [plan["variant"] for plan in plans(config)]
    if {"offload_jpeg", "joint"} & set(variants) and config["jpeg_quality"] is None:
        raise ValueError("a variant sends the frame as a JPEG, so jpeg_quality must be set")
    if scheduled := set(variants) & set(SCHEDULED):
        if not config.get("sla"):
            raise ValueError(f"{sorted(scheduled)} are planned for an sla, which must be set")
        LatencyBound(**config["sla"])  # raises ValueError for one that makes no sense
    if outage := config.get("edge_outage"):
        if set(outage) != {"stop_s", "start_s"} or not 0 < outage["stop_s"] < outage["start_s"]:
            raise ValueError(f"edge_outage needs 0 < stop_s < start_s, got {outage}")
    if not config["devices"] or len(set(config["devices"])) != len(config["devices"]):
        raise ValueError(f"devices must be a list of different devices, got {config['devices']}")
    if config["split"] not in FRAME_SPLITS:
        raise ValueError(f"split must be one of {FRAME_SPLITS}, got {config['split']!r}")
    if config["rate_hz"] is not None and config["rate_hz"] <= 0:
        raise ValueError("rate_hz must be positive, or null for back-to-back requests")
    for key in ("repeats", "rounds", "block_requests"):
        if config[key] < 1:
            raise ValueError(f"{key} must be at least 1, got {config[key]}")
    for key in ("block_warmup", "warmup_requests"):
        if config[key] < 0:
            raise ValueError(f"{key} must not be negative, got {config[key]}")
    if not config["traces"]:
        raise ValueError("traces must name at least one trace")


def plans(config: dict) -> list[dict]:
    """The entries of `variants` as {"label", "variant"} and, for a pinned plan, "k" and "tau".

    The label names the entry in the run's record and in the messages: the variant's name, or
    "pinned k=5 tau=0.9". Raises ValueError for an entry that cannot be run, and unless all
    labels differ.
    """
    entries = []
    for entry in config["variants"] or ():
        if isinstance(entry, str):
            if entry not in VARIANTS + SCHEDULED:
                raise ValueError(
                    f"unknown variant {entry!r}; expected one of {VARIANTS + SCHEDULED} "
                    f"or a {PINNED} plan"
                )
            entries.append({"label": entry, "variant": entry})
            continue
        if not isinstance(entry, dict) or set(entry) != {"variant", "k", "tau"}:
            raise ValueError(f"a plan must have the keys variant, k and tau, got {entry!r}")
        k, tau = entry["k"], entry["tau"]
        if entry["variant"] != PINNED:
            raise ValueError(f"only a {PINNED} plan is written out, got {entry['variant']!r}")
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError(f"k of a pinned plan must be a split point, got {k!r}")
        if isinstance(tau, bool) or not isinstance(tau, int | float) or not 0 < tau <= 1:
            raise ValueError(f"tau of a pinned plan must be in (0, 1], got {tau!r}")
        entries.append(
            {"label": f"{PINNED} k={k} tau={tau}", "variant": PINNED, "k": k, "tau": tau}
        )
    labels = [entry["label"] for entry in entries]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError(f"variants must be a list of different variants, got {labels}")
    return entries


def load_config(path: Path) -> dict:
    """Read and check the experiment config at `path`."""
    config = yaml.safe_load(path.read_text())
    check_config(config)
    return config


def read_trace(path: Path) -> list[dict[str, float]]:
    """The settings of a bandwidth trace: rate in Mbit/s, delay in ms and loss in % from time_s on.

    Raises ValueError unless the file has the columns of TRACE_FIELDS, starts at time 0 and
    moves forward in time.
    """
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != TRACE_FIELDS:
            raise ValueError(f"{path} must have the columns {TRACE_FIELDS}")
        rows = [{name: float(row[name]) for name in TRACE_FIELDS} for row in reader]
    if not rows or rows[0]["time_s"] != 0:
        raise ValueError(f"{path} must start with a setting at time 0")
    if any(later["time_s"] <= earlier["time_s"] for earlier, later in itertools.pairwise(rows)):
        raise ValueError(f"{path}: time_s must increase from row to row")
    for row in rows:
        if row["rate_mbit"] <= 0 or row["delay_ms"] < 0 or not 0 <= row["loss_pct"] <= MAX_LOSS_PCT:
            raise ValueError(f"{path}: not a link setting: {row}")
    return rows


def setting(row: dict[str, float]) -> tuple[float, float, float]:
    """(rate in Mbit/s, delay in ms, loss in %) of one row of a trace."""
    return row["rate_mbit"], row["delay_ms"], row["loss_pct"]


# ------------------------------------------------------------------------------ the order of a run


def block_order(variants: list[str], rounds: int, shift: int) -> list[list[str]]:
    """For each round, the order in which the variants serve their block.

    Round r starts with variant (r + shift) and goes on cyclically, so over as many rounds as
    there are variants each one is first once and last once.
    """
    count = len(variants)
    return [
        [variants[(round_ + shift + position) % count] for position in range(count)]
        for round_ in range(rounds)
    ]


def draw_frames(n_frames: int, count: int, key: str) -> list[int]:
    """`count` different frame indices below `n_frames`, fixed by `key`."""
    if count > n_frames:
        raise ValueError(f"the run needs {count} different frames, the split has {n_frames}")
    return random.Random(key).sample(range(n_frames), count)


def plan_run(
    config: dict, repeat: int, trace: str, n_frames: int, device: str | None = None
) -> list[dict]:
    """The blocks of one run in the order they are served.

    A block is {"round", "variant", "indices", "warmup"}: the frames to serve and how many of
    the first requests are not logged; "variant" is the label of an entry of `plans`. The
    warm-up blocks come first, with "round" None and nothing logged. The frames depend on the
    seed, the repeat and the trace; all variants of a round get the same ones. `device` is one
    of the config's devices (default: the first); each has its own frames and the same order.
    """
    variants = [plan["label"] for plan in plans(config)]
    per_block = config["block_warmup"] + config["block_requests"]
    warmup_each = math.ceil(config["warmup_requests"] / len(variants))
    key = f"{config['seed']}/{repeat}/{trace}"
    if device not in (None, config["devices"][0]):
        key += f"/{device}"  # the first device's key is what it was when there was only one
    frames = draw_frames(n_frames, max(config["rounds"] * per_block, warmup_each), key)

    blocks = []
    if warmup_each:
        blocks += [
            {
                "round": None,
                "variant": variant,
                "indices": frames[:warmup_each],
                "warmup": warmup_each,
            }
            for variant in variants
        ]
    for round_, order in enumerate(block_order(variants, config["rounds"], shift=repeat)):
        indices = frames[round_ * per_block : (round_ + 1) * per_block]
        blocks += [
            {
                "round": round_,
                "variant": variant,
                "indices": indices,
                "warmup": config["block_warmup"],
            }
            for variant in order
        ]
    return blocks


def phase_s(config: dict, repeat: int, trace: str, round_: int | None, device: str) -> float:
    """How long after the start of a block the first request of `device` arrives, in s.

    Random between 0 and the time between two arrivals, fixed by the seed and the arguments; 0
    for back-to-back requests.
    """
    if config["rate_hz"] is None:
        return 0.0
    key = f"phase/{config['seed']}/{repeat}/{trace}/{round_}/{device}"
    return random.Random(key).random() / config["rate_hz"]


def job(config: dict, block: dict) -> dict:
    """The job that makes the device agent serve `block` (see Agent in device/client.py)."""
    plan = next(plan for plan in plans(config) if plan["label"] == block["variant"])
    return {
        "checkpoint": config["checkpoint"],
        "frames_dir": config["frames"],
        "split": config["split"],
        "indices": block["indices"],
        "jpeg_quality": config["jpeg_quality"],
        "rate_hz": config["rate_hz"],
        "warmup": block["warmup"],
        "timeout_s": config["rpc_timeout_s"],
        "sla": config.get("sla"),
    } | {key: value for key, value in plan.items() if key != "label"}


# ------------------------------------------------------------------------------ the testbed


def _output(*command: str) -> str:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command[:4])} ... failed: {result.stderr.strip()}")
    return result.stdout.strip()


def source_hash(prefix: list[str], root: str | Path) -> str:
    """Hash of the package source under `root`, computed by `prefix` + python.

    An empty prefix computes it here; ["docker", "exec", <container>] computes it in a container.
    """
    python = [*prefix, "python"] if prefix else [sys.executable]
    return _output(*python, "-c", HASH_CODE, str(root))


def preflight(config: dict) -> dict:
    """Check that the testbed can run `config`; return facts about it for the run's record."""
    device = config["devices"][0]
    containers = (EDGE, *config["devices"])
    for container in containers:
        try:
            running = _output("docker", "inspect", "-f", "{{.State.Running}}", container)
        except RuntimeError:
            running = "false"
        if running != "true":
            raise RuntimeError(
                f"container {container} is not running: docker compose up -d --build"
            )
    here = source_hash([], SOURCE)
    for container in containers:
        if source_hash(["docker", "exec", container], SOURCE_IN_CONTAINER) != here:
            raise RuntimeError(
                f"the code in container {container} is not the code in this working tree: "
                "docker compose up -d --build"
            )
    served = _output("docker", "exec", EDGE, "printenv", "EDGE_CHECKPOINTS").split(",")
    if config["checkpoint"] not in served:
        raise RuntimeError(f"the edge serves {served}, not {config['checkpoint']}")
    if not (REPO_ROOT / config["checkpoint"]).is_file():
        raise RuntimeError(f"{config['checkpoint']} does not exist")
    cpus = [
        _output("docker", "inspect", "-f", "{{.HostConfig.CpusetCpus}}", name)
        for name in config["devices"]
    ]
    awake = all(deep_sleep_off(cpu) for cpu in cpus)
    if not awake:
        print(f"warning: deep sleep is not off on CPUs {cpus}; the devices' speed will drift")
    return {
        "source_hash": here,
        "git_commit": _output("git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"),
        "git_dirty": bool(_output("git", "-C", str(REPO_ROOT), "status", "--porcelain")),
        "device_cpu_max": _output("docker", "exec", device, "cat", CGROUP_CPU_MAX),
        "device_glibc_tunables": _output(
            "docker", "exec", device, "sh", "-c", "echo $GLIBC_TUNABLES"
        ),
        "device_deep_sleep_off": awake,
        "edge_cpus": _output("docker", "inspect", "-f", "{{.HostConfig.CpusetCpus}}", EDGE),
    }


def deep_sleep_off(cpu: str) -> bool | None:
    """True if the deepest sleep state of CPU `cpu` is switched off; None if that cannot be read.

    A device works in slices of 1 ms. If its core falls into deep sleep between them, waking up
    takes a part of the next slice that changes with whatever else the laptop does.
    """
    states = sorted(Path(CPU_IDLE.format(cpu=cpu)).glob("state*/disable"))
    return states[-1].read_text().strip() == "1" if states else None


def netem(container: str, *setting: object) -> None:
    """Set the link of `container` with scripts/netem.sh: (rate, delay, loss), or ("clear",)."""
    _output(str(NETEM), container, *(str(value) for value in setting))


class AgentProcess:
    """The device agent in `container`, started with docker exec and fed one job at a time.

    `stderr` is where its messages go, as for subprocess.Popen (default: where the runner's go).
    """

    def __init__(self, container: str, stderr: int | None = None) -> None:
        self.container = container
        self._process = subprocess.Popen(
            ["docker", "exec", "-i", container, "python", "-m", "edgeinf.device.client"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
        )

    def send(self, job: dict) -> None:
        """Send one job; the agent starts on it at once."""
        self._process.stdin.write(json.dumps(job) + "\n")
        self._process.stdin.flush()

    def receive(self) -> dict:
        """Wait for the next line of the agent: the reply to a job, or a streamed row."""
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError(f"the agent in {self.container} stopped; its messages are above")
        return json.loads(line)

    def close(self) -> None:
        """End the agent: it stops when its input closes."""
        self._process.stdin.close()
        try:
            self._process.wait(AGENT_EXIT_S)
        except subprocess.TimeoutExpired:
            self._process.kill()


def edge_is_serving() -> bool:
    """True if the edge container accepts connections, which it does once its models are loaded."""
    code = (
        "import os, socket; socket.create_connection(('localhost', int(os.environ['EDGE_PORT'])))"
    )
    command = ["docker", "exec", EDGE, "python", "-c", code]
    return subprocess.run(command, capture_output=True).returncode == 0


def start_edge() -> None:
    """Start the edge container (nothing happens if it runs) and wait until it serves."""
    _output("docker", "start", EDGE)
    deadline = time.monotonic() + EDGE_READY_S
    while not edge_is_serving():
        if time.monotonic() > deadline:
            raise RuntimeError(f"the edge does not serve {EDGE_READY_S:.0f} s after its start")
        time.sleep(EDGE_POLL_S)


# ------------------------------------------------------------------------------ events in a block

# (seconds after the start of the block, what it is, what does it)
Event = tuple[float, str, Callable[[], object]]


def block_events(config: dict, trace: list[dict[str, float]]) -> list[Event]:
    """What happens during a block, in order: the later settings of the trace, the edge outage."""

    def set_links(row: dict[str, float]) -> Callable[[], None]:
        return lambda: [netem(device, *setting(row)) for device in config["devices"]]

    events: list[Event] = [
        (row["time_s"], f"link {row['rate_mbit']:g} Mbit/s", set_links(row)) for row in trace[1:]
    ]
    if outage := config.get("edge_outage"):
        stop = ("docker", "stop", "-t", str(EDGE_STOP_GRACE_S), EDGE)
        events.append((outage["stop_s"], "edge stop", lambda: _output(*stop)))
        events.append((outage["start_s"], "edge start", start_edge))
    return sorted(events, key=lambda event: event[0])


class Replay:
    """Carries out `events` in a thread, from the moment it is entered; stops when it is left.

    `record` has, for every event carried out, what it was and the Unix times at which it began
    and at which it was done. An event that is not due when the block ends is left out. An error
    in an event is raised when the block ends.
    """

    def __init__(self, events: list[Event]) -> None:
        self.record: list[dict] = []
        self._events = events
        self._over = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        start = time.monotonic()
        try:
            for at_s, name, act in self._events:
                if self._over.wait(max(start + at_s - time.monotonic(), 0)):
                    return
                began = time.time()
                act()
                self.record.append({"event": name, "began": began, "done": time.time()})
        except Exception as error:  # handed to the main thread
            self._error = error

    def __enter__(self) -> Replay:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._over.set()
        self._thread.join()
        if self._error is not None:
            raise self._error


# ------------------------------------------------------------------------------ running


def run_once(
    config: dict,
    agents: dict[str, AgentProcess],
    repeat: int,
    trace: str,
    settings: list[dict[str, float]],
    n_frames: int,
    csv_path: Path,
) -> list[dict]:
    """Serve the blocks of one run, write its rows to `csv_path`, return a record per block.

    `agents` has the agent of every device, `settings` the rows of the trace. The links must be
    at the first setting.
    """
    records, medians, fallbacks = [], {}, 0
    events = block_events(config, settings)
    by_device = [plan_run(config, repeat, trace, n_frames, device) for device in agents]
    with RequestLog(csv_path) as log:
        for blocks in zip(*by_device, strict=True):
            block = blocks[0]
            if block["round"] is not None and events:
                if config.get("edge_outage"):
                    start_edge()
                for device in agents:
                    netem(device, *setting(settings[0]))
            started = time.time()
            with Replay(events if block["round"] is not None else []) as replay:
                for (device, agent), own in zip(agents.items(), blocks, strict=True):
                    work = job(config, own)
                    if len(agents) > 1:
                        shift_s = phase_s(config, repeat, trace, block["round"], device)
                        work["start_at"] = started + START_LEAD_S + shift_s
                    agent.send(work)
                replies = {device: agent.receive() for device, agent in agents.items()}
            reply = next(iter(replies.values()))
            rows = [row for each in replies.values() for row in each["rows"]]
            for row in rows:
                log.write(row)
                fallbacks += not row["edge_up"] and row["k"] < reply["n_blocks"]
            records.append(
                {
                    "round": block["round"],
                    "variant": block["variant"],
                    "requests": len(block["indices"]),
                    "logged": len(rows),
                    "started": started,
                    "seconds": round(time.time() - started, 3),
                    "minor_faults": reply["minor_faults"],
                    "n_blocks": reply["n_blocks"],
                    "link": reply["link"],  # the first device's estimate when the block ended
                    "links": {device: each["link"] for device, each in replies.items()},
                    "events": replay.record,
                }
            )
            medians.setdefault(block["variant"], []).extend(row["latency_ms"] for row in rows)
    summary = ", ".join(
        f"{variant} {statistics.median(values):.0f} ms"
        for variant, values in medians.items()
        if values
    )
    note = f"; {fallbacks} requests fell back to the device" if fallbacks else ""
    print(f"  repeat {repeat} {trace}: median latency {summary}{note}", flush=True)
    return records


def run(config_path: Path, force: bool = False, only: int | None = None) -> None:
    """Run the experiment described by the YAML file at `config_path`.

    `only` limits it to one repeat, so that repeats of two experiments can take turns.
    """
    config = load_config(config_path)
    if only is not None and not 0 <= only < config["repeats"]:
        raise ValueError(f"there is no repeat {only}: the config has {config['repeats']}")
    out_dir = RESULTS_DIR / config_path.stem
    traces = {name: read_trace(TRACE_DIR / f"{name}.csv") for name in config["traces"]}
    labels = REPO_ROOT / config["frames"] / LABELS_FILE.format(split=config["split"])
    if not labels.is_file():
        raise RuntimeError(f"{labels} not found: run scripts/export_frames.py first")
    n_frames = len(np.load(labels))
    os.sched_setaffinity(0, RUNNER_CPUS)
    testbed = preflight(config)

    names = [plan["label"] for plan in plans(config)]
    print(f"{config_path.stem}: {config['model']}, {names}, writing to {out_dir}")
    agents = {device: AgentProcess(device) for device in config["devices"]}
    try:
        for repeat in range(config["repeats"]) if only is None else [only]:
            order = list(traces)
            random.Random(config["seed"] + repeat).shuffle(order)
            for trace in order:
                csv_path = out_dir / f"{trace}_r{repeat}.csv"
                if csv_path.exists() and not force:
                    print(f"  repeat {repeat} {trace}: {csv_path.name} exists, skipped", flush=True)
                    continue
                settings = traces[trace]
                rate_mbit, delay_ms, loss_pct = setting(settings[0])
                for device in agents:
                    netem(device, rate_mbit, delay_ms, loss_pct)
                started = datetime.datetime.now().astimezone()
                partial = csv_path.with_name(csv_path.name + ".part")
                blocks = run_once(config, agents, repeat, trace, settings, n_frames, partial)
                record = {
                    "config_file": str(config_path),
                    "config": config,
                    "trace": {
                        "name": trace,
                        "rate_mbit": rate_mbit,
                        "delay_ms": delay_ms,
                        "loss_pct": loss_pct,
                        "settings": settings,  # the four values above are the first of them
                    },
                    "repeat": repeat,
                    "started": started.isoformat(timespec="seconds"),
                    "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                    "testbed": testbed,
                    "blocks": blocks,
                }
                csv_path.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
                partial.rename(csv_path)  # last: a CSV exists only for a run that is complete
    finally:
        # Every step is tried, whatever happens to the others: the next experiment needs them all.
        steps = [agent.close for agent in agents.values()]
        steps += [lambda device=device: netem(device, "clear") for device in agents]
        if config.get("edge_outage"):
            steps.append(start_edge)
        for step in steps:
            try:
                step()
            except (OSError, RuntimeError) as error:
                print(f"  cleaning up failed: {error}", file=sys.stderr, flush=True)
    print(f"done: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="YAML file describing the experiment")
    parser.add_argument("--force", action="store_true", help="run again what already has a CSV")
    parser.add_argument("--repeat", type=int, help="run only this repeat (counted from 0)")
    args = parser.parse_args()
    run(args.config, args.force, args.repeat)


if __name__ == "__main__":
    main()
