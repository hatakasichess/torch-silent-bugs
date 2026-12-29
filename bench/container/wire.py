"""The format of the observations: one JSON object per line. Plain data only, so reading it runs no code."""

import base64
import json
import math

import torch

DTYPES = {
    str(d).removeprefix("torch."): d for d in (torch.float32, torch.float64, torch.int64, torch.int32, torch.bool)
}


def encode(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().contiguous()
        return {
            "tensor": str(value.dtype).removeprefix("torch."),
            "shape": list(value.shape),
            "bytes": base64.b64encode(value.numpy().tobytes()).decode(),
        }
    if isinstance(value, dict):
        return {"dict": [[str(key), encode(item)] for key, item in value.items()]}
    if isinstance(value, (list, tuple)):
        return {"list": [encode(item) for item in value]}
    if value is None or isinstance(value, (bool, int, str)):
        return {"plain": value}
    return {"float": repr(float(value))}


def decode(data):
    if "tensor" in data:
        dtype, shape = DTYPES[data["tensor"]], data["shape"]
        raw = bytearray(base64.b64decode(data["bytes"], validate=True))
        if not raw:
            return torch.empty(shape, dtype=dtype)
        return torch.frombuffer(raw, dtype=dtype).reshape(shape)
    if "dict" in data:
        return {key: decode(item) for key, item in data["dict"]}
    if "list" in data:
        return [decode(item) for item in data["list"]]
    if "float" in data:
        return float(data["float"])
    return data["plain"]


def read_observations(text: str) -> dict:
    """The text was written by a process that also runs the submission. A line that breaks the format makes
    everything invalid, and so does a name that comes twice: only one of the two can be the real one."""
    seen = {}
    for line in text.split("\n"):
        if not line:
            continue
        record = json.loads(line)
        if set(record) != {"name", "value"} or not isinstance(record["name"], str) or record["name"] in seen:
            raise ValueError("a line has a wrong form or a repeated name")
        seen[record["name"]] = decode(record["value"])
    return seen


def finite(number: float) -> bool:
    return not (math.isnan(number) or math.isinf(number))
