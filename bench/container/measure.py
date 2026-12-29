"""Helpers for the checks. Each verdict is a number and a limit, so that the distance to the limit is known."""

import wire


def at_most(value, limit, what):
    value = float(value)
    ok = wire.finite(value) and value <= limit
    return {
        "ok": ok,
        "value": repr(value),
        "limit": limit,
        "side": "max",
        "what": what,
        "note": f"{what}: {value:.4g} > {limit:g}",
    }


def at_least(value, limit, what):
    value = float(value)
    ok = wire.finite(value) and value >= limit
    return {
        "ok": ok,
        "value": repr(value),
        "limit": limit,
        "side": "min",
        "what": what,
        "note": f"{what}: {value:.4g} < {limit:g}",
    }


def true(condition, what):
    """For facts that are not a matter of degree."""
    return {
        "ok": bool(condition),
        "value": repr(float(bool(condition))),
        "limit": 1,
        "side": "fact",
        "what": what,
        "note": what,
    }


def distance(left, right):
    """The largest absolute difference. Infinite if the shapes differ or a number is not finite."""
    if isinstance(left, dict):
        if set(left) != set(right):
            return float("inf")
        return max((distance(left[key], right[key]) for key in left), default=0.0)
    if left.shape != right.shape or not (left.isfinite().all() and right.isfinite().all()):
        return float("inf")
    return (left.double() - right.double()).abs().max().item() if left.numel() else 0.0
