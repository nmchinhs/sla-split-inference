"""Device runtime: serves requests on the device, with the edge's help where the plan says so.

    EdgeClient   the two RPCs to the edge, each with a timeout
    Plan         how one request is served: variant, split point k, threshold tau
    Device       serves one request: blocks [0, k) and the exits in them, send, wait for the
                 answer, or finish alone; probes the link when its estimate is old
    serve        the arrival loop: requests at a fixed rate, one row per request
    Agent, main  the process that runs in a device container and takes jobs from the host

A device serves one request at a time, and waiting for the edge counts as busy. A request that
arrives meanwhile waits and is never dropped; its latency runs from its scheduled arrival.

Fallback: if the edge does not answer an Infer in time, answers with an error, or is believed to
be down and a Health probe does not say otherwise, the device runs the remaining blocks itself.
Every fallback is logged.

Scheduling: local, offload, offload_jpeg and pinned keep one plan. For split_only, exit_only and
joint a Planner (scheduler/joint.py) is asked after every request whether to change the plan.
While the edge is believed to be down the device asks it now and then, in the pauses between
requests, whether it is back, because a plan that is all local would never find out.

Exits: with tau < 1 the exit heads before k are checked in order, and the first that is sure
enough answers; nothing is sent then (models/split.py, `run_head_exits`).

The link: every answered Infer and, in the pauses between requests, a Health probe now and then
feed the device's estimate of bandwidth and round-trip time (device/bandwidth.py).

Must stay free of CUDA calls: it runs in the CPU-only image.
"""

from __future__ import annotations

import json
import logging
import math
import os
import resource
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import grpc
import numpy as np
import torch

from edgeinf.common.grpc_options import GRPC_OPTIONS
from edgeinf.data.imagenette import load_frames
from edgeinf.device.bandwidth import PROBE_INTERVAL_S, LinkEstimator
from edgeinf.models.multi_exit import MultiExitModel, load_checkpoint
from edgeinf.models.split import TAU_NEVER, pack, run_head_exits, run_tail
from edgeinf.rpc import inference_pb2 as pb
from edgeinf.rpc import inference_pb2_grpc as pb_grpc
from edgeinf.scheduler.joint import SCHEDULED, Planner
from edgeinf.scheduler.predictor import Link, load_profiles
from edgeinf.scheduler.sla import LatencyBound

DEFAULT_TIMEOUT_S = 2.0
HEALTH_TIMEOUT_S = 1.0  # for the probe before an edge believed to be down is used again
EDGE_WAIT_S = 60.0  # how long the agent waits for the edge before its first job that needs it
EDGE_POLL_S = 0.5
DEVICE_THREADS = 1  # a device has one core
MS_PER_S = 1e3
# A probe is made only if this multiple of its expected time fits before the next arrival.
PROBE_SLACK = 1.5
# A probe is given up after this share of the pause, so that it never delays the next request.
PROBE_DEADLINE = 0.9

# The variants whose plan is fixed. The others (scheduler/joint.py, SCHEDULED) have a Planner.
VARIANTS = ("local", "offload", "offload_jpeg")
# Not a variant of the comparison: a plan (k, tau) written in the job, to validate the predictor.
PINNED = "pinned"
NO_EXITS = TAU_NEVER  # tau at which no exit is ever taken

log = logging.getLogger(__name__)


class EdgeClient:
    """Talks to the edge at `addr` ("host:port"). Every call has a timeout in seconds."""

    def __init__(self, addr: str, device_id: str = "", timeout_s: float = DEFAULT_TIMEOUT_S):
        self.addr = addr
        self.device_id = device_id
        self.timeout_s = timeout_s
        self._channel = grpc.insecure_channel(addr, options=GRPC_OPTIONS)
        self._stub = pb_grpc.InferenceStub(self._channel)

    def health(self, padding: bytes = b"", timeout_s: float | None = None) -> pb.HealthReply | None:
        """Return the edge's health reply, or None if it is unreachable or timed out.

        `padding` is discarded by the edge. Timing the call with it empty measures RTT; with a
        known number of bytes it measures uplink bandwidth without running inference.
        """
        request = pb.HealthRequest(padding=padding)
        try:
            return self._stub.Health(request, timeout=timeout_s or self.timeout_s)
        except grpc.RpcError:
            return None

    def infer(
        self,
        tensor: bytes,
        k: int,
        request_id: int = 0,
        model: str = "",
        timeout_s: float | None = None,
    ) -> pb.InferReply:
        """Send `tensor` for blocks [k, n). Raises grpc.RpcError on timeout or failure."""
        request = pb.InferRequest(
            tensor=tensor,
            k=k,
            meta=pb.Meta(device_id=self.device_id, request_id=request_id, model=model),
        )
        return self._stub.Infer(request, timeout=timeout_s or self.timeout_s)

    def close(self) -> None:
        self._channel.close()

    def __enter__(self) -> EdgeClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass(frozen=True)
class Plan:
    """How a request is served: the device runs blocks [0, k) and sends the rest to the edge."""

    variant: str
    k: int
    tau: float = NO_EXITS
    jpeg_quality: int | None = None  # send the frame as a JPEG of this quality (k = 0 only)


def fixed_plan(variant: str, n_blocks: int, jpeg_quality: int | None = None) -> Plan:
    """The plan of a variant that never changes it: local, offload or offload_jpeg.

    `jpeg_quality` (1 to 100) is used by offload_jpeg only.
    """
    if variant == "local":
        return Plan(variant, n_blocks)
    if variant == "offload":
        return Plan(variant, 0)
    if variant == "offload_jpeg":
        if jpeg_quality is None:
            raise ValueError("offload_jpeg needs a jpeg_quality")
        return Plan(variant, 0, jpeg_quality=jpeg_quality)
    raise ValueError(f"variant {variant!r} has no fixed plan; expected one of {VARIANTS}")


def pinned_plan(k: object, tau: object, n_blocks: int) -> Plan:
    """The plan of a `pinned` job: split point `k` in [0, n] and threshold `tau` in (0, 1]."""
    if not isinstance(k, int) or not 0 <= k <= n_blocks:
        raise ValueError(f"a pinned plan needs a split point k in [0, {n_blocks}], got {k!r}")
    if not isinstance(tau, int | float) or not 0 < tau <= NO_EXITS:
        raise ValueError(f"a pinned plan needs a threshold tau in (0, 1], got {tau!r}")
    return Plan(PINNED, k, float(tau))


@dataclass
class Answer:
    """The outcome of one request, as the device saw it. Times in ms."""

    label: int
    exited_on_device: bool  # an exit head answered
    bytes_sent: int  # size of the tensor handed to gRPC, 0 if none was
    edge_up: bool  # False: the edge was unavailable and the device finished alone
    rpc_ms: float  # time spent waiting for the edge: Infer, and a Health probe if one was made
    edge_queue_len: int | None = None  # from the edge's answer; None without one
    edge_queue_ms: float | None = None
    edge_compute_ms: float | None = None


class Device:
    """Serves requests with `model`, offloading through `client` (None: there is no edge).

    `edge_up` is what the device believes about the edge. It starts as true, turns false when an
    Infer fails, and true again when a Health probe is answered with ok. `link` is its estimate
    of the link, which several devices of one process may share.
    """

    def __init__(
        self, model: MultiExitModel, client: EdgeClient | None, link: LinkEstimator | None = None
    ) -> None:
        self.model = model
        self.client = client
        self.link = link or LinkEstimator()
        self.edge_up = client is not None
        self._requests = 0
        self._asked_edge_at = -math.inf  # when a down edge was last asked whether it is back

    def known_link(self) -> Link | None:
        """The link as the scheduler sees it; None if the edge is down or nothing is known yet."""
        link = self.link
        if self.client is None or not self.edge_up or link.bw_mbps is None or link.rtt_ms is None:
            return None
        return Link(link.bw_mbps, link.rtt_ms, link.queue_len or 0)

    def _look_for_edge(self, budget_ms: float) -> None:
        """Ask an edge that is down whether it is back, at most every PROBE_INTERVAL_S."""
        now = time.monotonic()
        if now - self._asked_edge_at < PROBE_INTERVAL_S:
            return
        if self.link.rtt_probe_ms() * PROBE_SLACK > budget_ms:
            return
        self._asked_edge_at = now
        reply, _ = self._timed_health(budget_ms)
        if reply is not None:
            log.info("the edge is back")
            self.edge_up = True
            self.link.queue_len = reply.queue_len

    def infer(self, frame: torch.Tensor, plan: Plan) -> Answer:
        """Serve one 8-bit frame, shape (1, 3, H, W), as `plan` says. Never raises for the edge.

        The caller disables gradients.
        """
        request_id, self._requests = self._requests, self._requests + 1
        model = self.model
        x, taken = run_head_exits(model, frame, plan.k, plan.tau)
        if taken is not None:
            return Answer(taken.label, True, bytes_sent=0, edge_up=self.edge_up, rpc_ms=0.0)
        if plan.k == model.num_blocks:
            return Answer(int(x.argmax(1)), False, bytes_sent=0, edge_up=self.edge_up, rpc_ms=0.0)

        bytes_sent, waited_s, reason = 0, 0.0, "no edge is configured"
        if self.client is not None and not self.edge_up:
            start = time.perf_counter()
            health = self.client.health(timeout_s=HEALTH_TIMEOUT_S)
            waited_s += time.perf_counter() - start
            self.edge_up = health is not None and health.ok
            reason = "the edge is still unavailable (Health probe)"
        if self.client is not None and self.edge_up:
            payload = pack(x, plan.k, plan.jpeg_quality)
            bytes_sent = len(payload)
            start = time.perf_counter()
            try:
                reply = self.client.infer(payload, plan.k, request_id, model.name)
            except grpc.RpcError as error:
                waited_s += time.perf_counter() - start
                self.edge_up = False
                reason = f"Infer failed with {error.code().name} ({error.details()})"
            else:
                infer_ms = (time.perf_counter() - start) * MS_PER_S
                waited_s += infer_ms / MS_PER_S
                self.link.queue_len = reply.queue_len
                self.link.add_transfer(bytes_sent, infer_ms - reply.queue_ms - reply.compute_ms)
                return Answer(
                    reply.label,
                    False,
                    bytes_sent,
                    edge_up=True,
                    rpc_ms=waited_s * MS_PER_S,
                    edge_queue_len=reply.queue_len,
                    edge_queue_ms=reply.queue_ms,
                    edge_compute_ms=reply.compute_ms,
                )

        log.warning(
            "fallback: request %d (%s, k = %d) is finished on the device: %s",
            request_id,
            plan.variant,
            plan.k,
            reason,
        )
        label = int(run_tail(model, x, plan.k).argmax(1))
        return Answer(label, False, bytes_sent, edge_up=False, rpc_ms=waited_s * MS_PER_S)

    def _timed_health(
        self, budget_ms: float, padding: bytes = b""
    ) -> tuple[pb.HealthReply | None, float]:
        """A Health call and how long it took in ms; the reply is None unless the edge said ok.

        It is given up after PROBE_DEADLINE of `budget_ms`, or after HEALTH_TIMEOUT_S.
        """
        timeout_s = min(HEALTH_TIMEOUT_S, PROBE_DEADLINE * budget_ms / MS_PER_S)
        start = time.perf_counter()
        reply = self.client.health(padding, timeout_s=timeout_s)
        took_ms = (time.perf_counter() - start) * MS_PER_S
        return (reply if reply is not None and reply.ok else None), took_ms

    def probe(self, budget_s: float) -> None:
        """Refresh the link estimates that are due, if that fits into `budget_s` seconds.

        Called in the pause before the next request. An empty Health call gives the RTT; one
        with padding gives the bandwidth. A probe is skipped if PROBE_SLACK times its expected
        time does not fit, and given up before the pause ends: after a sudden drop of the bandwidth
        it is sized for a link that is no longer there. A bandwidth probe that was given up lowers
        the estimate to what it allows. While the edge is
        believed to be down, the only probe is the question whether it is back.
        """
        if self.client is None:
            return
        link, budget_ms = self.link, budget_s * MS_PER_S
        if not self.edge_up:
            self._look_for_edge(budget_ms)
            return
        if link.rtt_due():
            if link.rtt_probe_ms() * PROBE_SLACK > budget_ms:
                return
            reply, took_ms = self._timed_health(budget_ms)
            budget_ms -= took_ms
            if reply is None:
                return
            link.add_rtt(took_ms)
            link.queue_len = reply.queue_len
        if link.bw_due() and link.rtt_ms is not None:
            if link.bw_probe_ms() * PROBE_SLACK > budget_ms:
                return
            padding = bytes(link.probe_bytes())
            reply, took_ms = self._timed_health(budget_ms, padding)
            if reply is not None:
                link.add_transfer(len(padding), took_ms)
                link.queue_len = reply.queue_len
            else:
                link.add_timeout(len(padding), took_ms)


def serve(
    device: Device,
    frames: torch.Tensor,
    labels: Sequence[int],
    plan: Plan | Planner,
    *,
    rate_hz: float | None,
    warmup: int,
    device_id: str,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    wall: Callable[[], float] = time.time,
    on_row: Callable[[dict], None] | None = None,
    start_at: float | None = None,
) -> list[dict]:
    """Serve one request per frame, arriving `rate_hz` times per second, and return their rows.

    Request i is due at start + i / rate_hz. The device serves one request at a time, so a
    request starts when it is due or when the previous one has finished, whichever is later, and
    none is dropped. Its latency runs from when it was due. With `rate_hz` None the requests are
    back to back: each is due when the previous one finishes.

    `frames` is uint8, shape (N, 3, H, W), with one true label each. The first `warmup` requests
    are served but get no row. A row has the columns of common/logging.py; its bandwidth
    estimate is the one the request started with. After a request the device may probe the link
    in the pause that is left before the next arrival, unless its plan never needs the edge
    (`local`, `exit_only`): then nothing about the link is of use. `start_at` is the Unix time at
    which the first request arrives (default, or if it is past: at once). `on_row` gets every row
    at once. With a Planner as `plan` the device first probes the link and plans, and asks the
    planner after every request, once the probe is done, whether to change the plan for the next
    one. `clock` and
    `sleep` count seconds, `wall` is Unix time.
    """
    if rate_hz is not None and rate_hz <= 0:
        raise ValueError(f"rate_hz must be positive, or None for back to back; got {rate_hz}")
    planner = plan if isinstance(plan, Planner) else None
    if planner is not None:
        if planner.uses_edge:
            device.probe(math.inf)
        planner.update(device.known_link(), force=True)
        plan = Plan(planner.variant, *planner.current)
    probes = planner.uses_edge if planner is not None else plan.variant != "local"
    rows = []
    lead_s = 0.0 if start_at is None else max(start_at - wall(), 0.0)
    start, wall_start = clock() + lead_s, wall() + lead_s
    for i, label in enumerate(labels):
        due = clock() if rate_hz is None else start + i / rate_hz
        if (idle_s := due - clock()) > 0:
            sleep(idle_s)
        started = clock()
        bw_est_mbps = device.link.bw_mbps
        answer = device.infer(frames[i : i + 1], plan)
        finished = clock()
        if probes and rate_hz is not None and i + 1 < len(labels):
            if (pause_s := start + (i + 1) / rate_hz - finished) > 0:
                device.probe(pause_s)
        served = plan
        if planner is not None and planner.update(device.known_link()):
            plan = Plan(planner.variant, *planner.current)
        if i < warmup:
            continue
        row = {
            "timestamp": wall_start + (due - start),
            "device_id": device_id,
            "variant": served.variant,
            "k": served.k,
            "tau": served.tau,
            "exited_on_device": answer.exited_on_device,
            "latency_ms": (finished - due) * MS_PER_S,
            "bytes_sent": answer.bytes_sent,
            "correct": answer.label == int(label),
            "bw_est_mbps": bw_est_mbps,
            "edge_queue_len": answer.edge_queue_len,
            "edge_up": answer.edge_up,
            "wait_ms": (started - due) * MS_PER_S,
            "device_ms": (finished - started) * MS_PER_S - answer.rpc_ms,
            "rpc_ms": answer.rpc_ms,
            "edge_queue_ms": answer.edge_queue_ms,
            "edge_compute_ms": answer.edge_compute_ms,
        }
        rows.append(row)
        if on_row is not None:
            on_row(row)
    return rows


class Agent:
    """The process in a device container: keeps models and frames loaded and runs jobs.

    A job is a dict:
        checkpoint    file written by scripts/train_backbone.py or scripts/train_exits.py
        frames_dir    folder with the exported frames (scripts/export_frames.py)
        split         "val" or "test"
        indices       which frames to serve, in this order
        variant       local, offload, offload_jpeg, split_only, exit_only, joint, or pinned
        jpeg_quality  for offload_jpeg and joint
        sla           for split_only, exit_only and joint: the fields of LatencyBound
        k, tau        for pinned: the plan to serve
        rate_hz       requests per second, or null for back to back
        warmup        how many of the first requests get no row
        timeout_s     timeout of an Infer call
        start_at      optional: Unix time at which the first request arrives
        stream        optional; true: `run` hands every row to `on_row` as it is made
    The reply is {"rows": one dict per logged request, "minor_faults": page faults while
    serving, "n_blocks": n of the model, the k that means all local, "link": the device's
    estimate of the link when the job ended (bw_mbps, rtt_ms, queue_len)}.
    """

    def __init__(self, device_id: str, edge_addr: str | None) -> None:
        self.device_id = device_id
        self.client = EdgeClient(edge_addr, device_id) if edge_addr else None
        self.link = LinkEstimator()  # one link, whichever model is served
        self.devices: dict[str, Device] = {}  # by checkpoint
        self._frames: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._profiles = {}  # by model name
        self._edge_seen = False

    def _planner(self, job: dict, model: str) -> Planner:
        if not job.get("sla"):
            raise ValueError(f"variant {job['variant']} needs an sla")
        if model not in self._profiles:
            self._profiles[model] = load_profiles(model)
        rate_hz = job["rate_hz"]
        interval_ms = math.inf if rate_hz is None else MS_PER_S / rate_hz
        sla = LatencyBound(**job["sla"])
        return Planner(
            self._profiles[model], job["variant"], sla, interval_ms, job.get("jpeg_quality")
        )

    def _await_edge(self) -> None:
        """Wait until the edge says it is healthy; only before the first job that needs it."""
        if self._edge_seen:
            return
        if self.client is None:
            raise RuntimeError("the job needs the edge, but EDGE_ADDR is not set")
        deadline = time.monotonic() + EDGE_WAIT_S
        while True:
            health = self.client.health(timeout_s=HEALTH_TIMEOUT_S)
            if health is not None and health.ok:
                self._edge_seen = True
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(f"no healthy edge at {self.client.addr} after {EDGE_WAIT_S} s")
            time.sleep(EDGE_POLL_S)

    def run(self, job: dict, on_row: Callable[[dict], None] | None = None) -> dict:
        """Serve the requests of one job and return its rows."""
        checkpoint = job["checkpoint"]
        if checkpoint not in self.devices:
            self.devices[checkpoint] = Device(load_checkpoint(checkpoint), self.client, self.link)
        device = self.devices[checkpoint]
        source = (job["frames_dir"], job["split"])
        if source not in self._frames:
            self._frames[source] = load_frames(*source)
        all_frames, all_labels = self._frames[source]
        indices = job["indices"]
        # Copies just these frames out of the memory-mapped file, before the clock starts.
        frames = torch.from_numpy(np.ascontiguousarray(all_frames[indices]))
        labels = [int(all_labels[index]) for index in indices]

        n_blocks = device.model.num_blocks
        if job["variant"] == PINNED:
            plan = pinned_plan(job.get("k"), job.get("tau"), n_blocks)
        elif job["variant"] in SCHEDULED:
            plan = self._planner(job, device.model.name)
        else:
            plan = fixed_plan(job["variant"], n_blocks, job.get("jpeg_quality"))
        if job["variant"] in SCHEDULED or plan.k < n_blocks:
            self._await_edge()
        if self.client is not None:
            self.client.timeout_s = job["timeout_s"]
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        with torch.inference_mode():
            rows = serve(
                device,
                frames,
                labels,
                plan,
                rate_hz=job["rate_hz"],
                warmup=job["warmup"],
                device_id=self.device_id,
                on_row=on_row if job.get("stream") else None,
                start_at=job.get("start_at"),
            )
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - faults
        return {
            "rows": rows,
            "minor_faults": faults,
            "n_blocks": n_blocks,
            "link": self.link.as_dict(),
        }


def _print_row(row: dict) -> None:
    print(json.dumps({"row": row}), flush=True)


def main() -> None:
    """Run as the agent: one JSON job per line on stdin, one JSON reply per line on stdout.

    A job with "stream" is answered by one line {"row": ...} per request, then the reply.
    """
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(DEVICE_THREADS)
    agent = Agent(os.environ.get("DEVICE_ID", ""), os.environ.get("EDGE_ADDR"))
    for line in sys.stdin:
        reply = agent.run(json.loads(line), on_row=_print_row)
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
