"""Chalk: its grain, and words in our own handwriting ("not played")."""
import importlib.util

import cv2
import numpy as np
import skia

import plan
from board import noise_tile

_s = importlib.util.spec_from_file_location("hand14", plan.ROOT / "edits/stress-relief-game14/hand.py")
hand = importlib.util.module_from_spec(_s)
_s.loader.exec_module(hand)


def grain(shape, seed, lo=.30, hi=.95):
    """how much chalk sticks: fine tooth of the slate, a little streaky"""
    n = noise_tile(seed)
    r = np.random.default_rng(seed + 50)
    f = cv2.GaussianBlur(np.tile(r.normal(0, 1, (1024, 1024)).astype(np.float32), (2, 2)), (0, 0), 1.0)[:1024, :1024]
    f = f / f.std() * .8 + n * .35
    f = 1 / (1 + np.exp(-(f + .55) * 2.4))
    f = lo + (hi - lo) * f
    h, w = shape
    return np.tile(f, (h // 1024 + 1, w // 1024 + 1))[:h, :w].astype(np.float32)


def write(img, s, x, y, size, w, seed=0, alpha=1.0):
    """our one-line handwriting; (x, y) baseline start in px"""
    sf = skia.Surface.MakeRasterN32Premul(img.shape[1], img.shape[0])
    cv = sf.getCanvas()
    cv.translate(x, y)
    lines, wd = hand.layout(s, size)
    for j, p in enumerate(lines):
        if len(p) < 2:
            continue
        q = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE, StrokeWidth=w, Style=skia.Paint.kStroke_Style, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
        cv.drawPath(hand.path_of(hand.wobble(p, .8, hand.seed(s, j, seed))), q)
    a = sf.makeImageSnapshot().toarray()[..., 3].astype(np.float32) / 255
    np.maximum(img, a * alpha, out=img)
    return wd
