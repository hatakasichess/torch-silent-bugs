"""Runs one command in a new, locked-down container and returns what came out of it."""

import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

IMAGE = "torch-silent-bugs:torch-2.16.0"
OUTPUT_LIMIT = 40_000_000  # bytes per stream
DOCKER_FAILED = 125  # `docker run` uses this code when the container could not be started


class HarnessError(Exception):
    """The benchmark itself failed. This is never a verdict about a submission."""


@dataclass
class RunResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    flooded: bool


def docker_command(
    name: str, command: list[str], mounts: dict[Path, str], workdir: str, env: dict[str, str]
) -> list[str]:
    """`mounts` maps a path on the host to a path in the container. All mounts are read-only."""
    args = [
        "docker", "run", "--rm", "--name", name,
        "--network", "none",
        "--read-only", "--tmpfs", "/tmp:size=64m,mode=1777",
        "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--memory", "1g", "--memory-swap", "1g", "--cpus", "1", "--pids-limit", "128",
        "--log-driver", "none",
        "--env", "HOME=/tmp",
        "--workdir", workdir,
    ]  # fmt: skip
    for key, value in env.items():
        args += ["--env", f"{key}={value}"]
    for source, target in mounts.items():
        args += ["--mount", f"type=bind,source={source.resolve()},target={target},readonly"]
    return [*args, IMAGE, *command]


def run(
    command: list[str],
    mounts: dict[Path, str],
    workdir: str = "/tmp",
    timeout: float = 180,
    env: dict[str, str] | None = None,
    output_limit: int = OUTPUT_LIMIT,
) -> RunResult:
    name = f"torch-silent-bugs-{uuid.uuid4().hex[:12]}"
    process = subprocess.Popen(
        docker_command(name, command, mounts, workdir, env or {}),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    flooded = threading.Event()

    def read(stream, kept: bytearray) -> None:
        # Keeps at most `output_limit` bytes: a submission must not be able to fill the memory of the host.
        # The rest is still read and dropped, because Docker cannot stop a container whose output is stuck.
        with stream:
            while chunk := stream.read1(65536):
                kept += chunk[: output_limit - len(kept)]
                if len(kept) == output_limit:
                    flooded.set()

    out, err = bytearray(), bytearray()
    readers = [
        threading.Thread(target=read, args=(process.stdout, out)),
        threading.Thread(target=read, args=(process.stderr, err)),
    ]
    for reader in readers:
        reader.start()

    deadline = time.monotonic() + timeout
    timed_out = False
    while process.poll() is None:
        timed_out = time.monotonic() > deadline
        if timed_out or flooded.is_set():
            try:
                subprocess.run(["docker", "rm", "--force", name], capture_output=True, timeout=30)
            except subprocess.TimeoutExpired:
                raise HarnessError(f"Docker cannot stop the container {name}") from None
            finally:
                process.kill()
                process.wait()
            break
        time.sleep(0.05)
    for reader in readers:
        reader.join()

    stderr = err.decode(errors="replace")
    if process.returncode == DOCKER_FAILED:
        raise HarnessError(f"docker run failed: {stderr.strip()}")
    return RunResult(process.returncode, out.decode(errors="replace"), stderr, timed_out, flooded.is_set())


def ensure_image() -> None:
    try:
        found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    except FileNotFoundError:
        raise HarnessError("Docker is not installed") from None
    if found.returncode:
        raise HarnessError(f"build the image first: docker build -t {IMAGE} docker")
