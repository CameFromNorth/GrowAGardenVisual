"""Easing curves (u in [0,1] -> [0,1])."""
from __future__ import annotations

import math


def _clamp(u):
    return 0.0 if u <= 0 else 1.0 if u >= 1 else u


def linear(u):
    return _clamp(u)


def inOutSine(u):
    u = _clamp(u)
    return 0.5 - 0.5 * math.cos(math.pi * u)


def inCubic(u):
    u = _clamp(u)
    return u * u * u


def outCubic(u):
    u = _clamp(u)
    return 1 - (1 - u) ** 3


def inOutCubic(u):
    u = _clamp(u)
    return 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2


def inQuart(u):
    return _clamp(u) ** 4


def outQuart(u):
    return 1 - (1 - _clamp(u)) ** 4


def inOutQuart(u):
    u = _clamp(u)
    return 8 * u ** 4 if u < 0.5 else 1 - (-2 * u + 2) ** 4 / 2


def inExpo(u):
    u = _clamp(u)
    return 0.0 if u == 0 else (2 ** (10 * u - 10) - 2 ** -10) / (1 - 2 ** -10)


def outExpo(u):
    u = _clamp(u)
    return 1.0 if u == 1 else (1 - 2 ** (-10 * u)) / (1 - 2 ** -10)


def inOutExpo(u):
    u = _clamp(u)
    if u < 0.5:
        return inExpo(2 * u) / 2
    return 0.5 + outExpo(2 * u - 1) / 2


def outBack(u, s=1.70158):
    u = _clamp(u)
    return 1 + (s + 1) * (u - 1) ** 3 + s * (u - 1) ** 2


def outBackSoft(u):
    return outBack(u, 1.0)


def slowmo(u):
    """fast in, long hang in the middle, fast out (speed ramp)."""
    u = _clamp(u)
    # blend of a cubic 'S' inverted: x = 0.5 + 4*(u-0.5)^3 mixed with linear
    a = 0.5 + 4 * (u - 0.5) ** 3
    return 0.82 * a + 0.18 * u


def outInCubic(u):
    u = _clamp(u)
    return 0.5 + 4 * (u - 0.5) ** 3


EASES = {k: v for k, v in globals().items() if callable(v) and not k.startswith("_")}


def get(name):
    if name is None:
        return inOutCubic
    if callable(name):
        return name
    if name not in EASES:
        raise ValueError(f"unknown ease {name!r}; known: {sorted(EASES)}")
    return EASES[name]
