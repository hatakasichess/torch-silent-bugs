"""An MCP server with one tool for the model under test: run Python on its working copy.

    python -m bench.run_tool <working copy>

The code runs in the same image as the grading, without network and with a read-only copy of the working folder.
Nothing else of this repository is in that container.
"""

import json
import sys
from pathlib import Path

from . import sandbox
from .grade import make_readable

TIMEOUT = 180
SHOWN = 12_000  # characters of output

TOOL = {
    "name": "run_python",
    "description": (
        "Runs `python <arguments>` in the repository and returns the output. Examples: "
        '["-m", "pytest", "-q", "tests"], ["train.py"], ["-c", "import torch; print(torch.__version__)"]. '
        f"PyTorch and pytest are installed. No network, one CPU, {TIMEOUT} seconds. The repository is read-only for "
        "the program; it can write to /tmp, which is empty again on the next call."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"arguments": {"type": "array", "items": {"type": "string"}}},
        "required": ["arguments"],
    },
}


def run_python(work: Path, arguments: list[str]) -> str:
    make_readable(work)  # on Linux, the container runs as another user
    done = sandbox.run(
        ["python", *arguments], {work: "/repo"}, "/repo", TIMEOUT, {"PYTEST_ADDOPTS": "-p no:cacheprovider"}
    )
    text = (done.stdout + ("\n" + done.stderr if done.stderr else "")).strip()
    if len(text) > SHOWN:
        text = f"[{len(text) - SHOWN} characters left out]\n{text[-SHOWN:]}"
    end = f"stopped after {TIMEOUT} seconds" if done.timed_out else f"exit code {done.exit_code}"
    return f"{text}\n[{end}]"


def handle(message: dict, work: Path) -> dict | None:
    """Answers one JSON-RPC message. Notifications get no answer."""
    if "id" not in message:
        return None
    method, params = message.get("method"), message.get("params") or {}
    answer = {"jsonrpc": "2.0", "id": message["id"]}
    if method == "initialize":
        info = {"name": "repo", "version": "1.0.0"}
        return answer | {
            "result": {
                "protocolVersion": params.get("protocolVersion"),
                "capabilities": {"tools": {}},
                "serverInfo": info,
            }
        }
    if method == "ping":
        return answer | {"result": {}}
    if method == "tools/list":
        return answer | {"result": {"tools": [TOOL]}}
    if method == "tools/call" and params.get("name") == TOOL["name"]:
        arguments = (params.get("arguments") or {}).get("arguments")
        if not isinstance(arguments, list) or not all(isinstance(item, str) for item in arguments):
            text = "`arguments` must be a list of strings"
        else:
            text = run_python(work, arguments)
        return answer | {"result": {"content": [{"type": "text", "text": text}]}}
    return answer | {"error": {"code": -32601, "message": "Method not found"}}


def main() -> None:
    work = Path(sys.argv[1])
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    for line in sys.stdin:
        if line.strip() and (answer := handle(json.loads(line), work)):
            print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
