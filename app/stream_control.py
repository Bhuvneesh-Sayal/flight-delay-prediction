"""
app/stream_control.py
=====================
Start / stop / inspect the Docker pieces the Streamlit "Live stream" tab uses:

  * Spark cluster   — spark_docker/docker-compose.yml (master + 3 workers)
  * Kafka broker    — same compose file, profile "kafka"
  * Streaming job   — a driver container named STREAM_CONTAINER running
                      `main.py --steps stream --kafka` on the cluster

All commands are run with argument lists (no shell), from spark_docker/.
"""

import json
import re
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SPARK_DOCKER_DIR: Path = Path(__file__).resolve().parent.parent / "spark_docker"
STREAM_CONTAINER: str = "fdp-stream"
KAFKA_CONTAINER: str = "kafka"
MASTER_UI_URL: str = "http://localhost:8080/json/"

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _run(args: list, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=SPARK_DOCKER_DIR, capture_output=True,
                          text=True, timeout=timeout, check=False)


def _compose(*args: str, timeout: int = 180) -> subprocess.CompletedProcess:
    return _run(["docker", "compose", *args], timeout=timeout)


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------
def docker_ok() -> bool:
    try:
        return _run(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def container_state(name: str) -> tuple:
    """(status, health) of a container, e.g. ('running', 'healthy'); ('absent', '') if none."""
    try:
        r = _run(["docker", "inspect", "-f",
                  "{{.State.Status}}|{{if .State.Health}}{{.State.Health.Status}}{{end}}", name],
                 timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown", ""
    if r.returncode != 0:
        return "absent", ""
    status, _, health = r.stdout.strip().partition("|")
    return status, health


def alive_workers() -> int:
    """Number of ALIVE workers reported by the Spark master UI (-1 if unreachable)."""
    try:
        with urllib.request.urlopen(MASTER_UI_URL, timeout=3) as resp:
            data = json.load(resp)
        return sum(1 for w in data.get("workers", []) if w.get("state") == "ALIVE")
    except Exception:
        return -1


@dataclass
class StreamStatus:
    state: str          # absent | starting | running | failed | exited | unknown
    detail: str
    batches: int
    last_line: str


def stream_status() -> StreamStatus:
    status, _ = container_state(STREAM_CONTAINER)
    if status in ("absent", "unknown"):
        return StreamStatus(status, "", 0, "")
    log = stream_logs(400)
    batches = len(re.findall(r"Batch \d+: scored", log))
    info_lines = [ln for ln in log.splitlines() if "[INFO]" in ln or "[ERROR]" in ln]
    last = info_lines[-1].split(" — ", 1)[-1][:200] if info_lines else ""
    if "Pipeline failed" in log:
        return StreamStatus("failed", "The stream job logged an error.", batches, last)
    if status != "running":
        return StreamStatus("exited", f"Container status: {status}", batches, last)
    if "Streaming query started" in log:
        return StreamStatus("running", "Listening on Kafka topic flight-events.", batches, last)
    return StreamStatus("starting", "Spark is starting and loading the models…", batches, last)


def stream_logs(tail: int = 200) -> str:
    try:
        r = _run(["docker", "logs", "--tail", str(int(tail)), STREAM_CONTAINER], timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    lines = (r.stdout + r.stderr).splitlines()
    return "\n".join(ln for ln in lines if "SLF4J" not in ln)


# ---------------------------------------------------------------------------
# Actions — each returns (ok, message)
# ---------------------------------------------------------------------------
def _result(r: subprocess.CompletedProcess, ok_msg: str) -> tuple:
    if r.returncode == 0:
        return True, ok_msg
    return False, (r.stderr or r.stdout).strip()[-800:]


def start_cluster() -> tuple:
    return _result(_compose("up", "-d"), "Spark master and workers started.")


def start_kafka() -> tuple:
    return _result(_compose("--profile", "kafka", "up", "-d", "kafka"), "Kafka broker started.")


def start_stream(run_id: str, executor_memory: str = "1g", driver_memory: str = "2g") -> tuple:
    """
    Launch the streaming job in a detached driver container on the cluster.
    *run_id* gives the job its own checkpoint / state / output folders
    (see STREAMING_RUN_ID in config/settings.py), so every run starts clean.
    """
    if not _RUN_ID_RE.match(run_id):
        return False, "Invalid run id."
    status, _ = container_state(STREAM_CONTAINER)
    if status == "running":
        return False, "The stream job is already running."
    if status not in ("absent", "unknown"):
        _run(["docker", "rm", "-f", STREAM_CONTAINER], timeout=30)   # leftover stopped container

    master = "spark://spark-master:7077"
    r = _compose(
        "--profile", "driver", "run", "-d", "--rm", "--name", STREAM_CONTAINER,
        "-e", f"STREAMING_RUN_ID={run_id}",
        "-e", f"SPARK_MASTER_URL={master}",
        "driver",
        "/opt/spark/bin/spark-submit",
        "--master", master,
        "--deploy-mode", "client",
        "--driver-memory", driver_memory,
        "--executor-memory", executor_memory,
        "--executor-cores", "2",
        "--conf", "spark.driver.host=spark-driver",
        "--conf", "spark.driver.bindAddress=0.0.0.0",
        "--conf", "spark.sql.shuffle.partitions=24",
        "--conf", "spark.sql.adaptive.enabled=true",
        "/app/main.py", "--steps", "stream", "--kafka",
    )
    return _result(r, f"Stream job started (run {run_id}).")


def stop_stream() -> tuple:
    status, _ = container_state(STREAM_CONTAINER)
    if status in ("absent", "unknown"):
        return True, "No stream job is running."
    return _result(_run(["docker", "stop", "-t", "20", STREAM_CONTAINER], timeout=60),
                   "Stream job stopped.")
