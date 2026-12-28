"""Checks on the picture.

check.py [--timeline FILE]            the plan: every word on screen inside the 5 % margin, moves shown right, landings in view, nothing still for long
check.py --film FILE [--range t0,t1]  the finished file: frame count, decoding, no dark picture for more than 1.5 s, no still picture, sound"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board as BD                                      # noqa: E402
import draw as DR                                       # noqa: E402
import layout as L                                      # noqa: E402
import render as R                                      # noqa: E402
import tl as TL                                         # noqa: E402

bad = []


def fail(*a):
    bad.append(a)
    print("  FAIL", *a)


def plan(path):
    s = R.Show.__new__(R.Show)
    s.tl = T = TL.Timeline(path)
    s.giants = {}
    s.b = BD.Board.__new__(BD.Board)
    s.R = s.G = s.U = s.V = np.zeros((2, 2), np.float32)
    print("%s: %d beats, %d pictures, %.2f s, %d frames" % (path, len(T.beats), len(T.runs), T.duration, T.nf))
    # moves: what the renderer puts on the squares after every landing is the position python-chess has
    n, gaps = 0, []
    for r in T.runs:
        if r.kind != "board":
            continue
        s.b.use(r)
        bd = chess.Board()
        if not r.not_played:
            for m in T.games[r.key[0]][0][:r.first]:
                bd.push(m)
            assert r.start == {q: p.symbol() for q, p in bd.piece_map().items()}
        t = r.t0
        for k, m in enumerate(r.moves):
            if not r.t0 < m["t"] < r.t1:
                fail(r.beats[0]["id"], m["san"], "lands outside its beat")
            if k and m["t"] - t < .5 - 1e-6:
                fail(r.beats[0]["id"], m["san"], "%.2f s after the move before" % (m["t"] - t))
            if k:
                gaps.append(m["t"] - t)
            elif m["t"] - r.t0 < .30:
                print("  note: %s %s lands %.2f s after the cut at %.2f s: hardly seen" % (r.beats[0]["id"], m["san"], m["t"] - r.t0, r.t0))
            t = m["t"]
            pos, q, _ = s.b.state(t + .001)
            if not r.not_played:
                bd.push(T.games[r.key[0]][0][m["ply"] - 1])
                assert pos == {q_: p.symbol() for q_, p in bd.piece_map().items()}, (r.beats[0]["id"], m["san"])
            if m["emph"] == "mate" and not m["mate"]:
                fail(r.beats[0]["id"], m["san"], "is called mate and is not")
            for d in (.03, .12, .25):                   # the piece that lands is whole inside the window
                if m["t"] + d > r.t1 - max(.02, T.dive(r)) or m["t"] < r.t0 + T.rise(r):
                    continue
                c, edge = s.cam(r, m["t"] + d)
                for sq in [m["b"]] + ([m["king"]] if m["mate"] else []):
                    x, y = BD.sq_xy(sq, r.flip)
                    v = [[p / L.K for p in c.pt(x + e * .38 * L.SQ, y + h * L.SQ)] for e in (-1, 1) for h in (.10, -.98)]
                    out = max(max(edge - p[0], p[0] - L.W0, -p[1], p[1] - L.H0) for p in v)
                    if out > 6:
                        fail(r.beats[0]["id"], m["san"], chess.square_name(sq), "cut off by %d px, %.2f s after it lands" % (out, d))
            n += 1
    print("moves: %d, all as in the PGN; shortest time between two moves %.2f s" % (n, min(gaps) if gaps else 0))
    # the camera never jumps inside a picture
    worst = (0, 0)
    for r in T.runs:
        if r.kind != "board":
            continue
        old = None
        for i in range(int(r.t0 * L.FPS) + 1, int(r.t1 * L.FPS)):
            c, _ = s.cam(r, i / L.FPS)
            p = np.array([c.pt(L.BX + a * L.SQ, L.BY + b * L.SQ) for a in (1, 4, 7) for b in (1, 4, 7)]) / L.K
            if old is not None:
                near = (np.abs(p - [1385, 540]) < 540).all(1) & (np.abs(old - [1385, 540]) < 540).all(1)
                v = np.abs(p - old).max(1)[near].max(initial=0)
                worst = max(worst, (v, i / L.FPS))
                if v > 200:
                    fail(r.beats[0]["id"], "the camera jumps %d px at %.2f s" % (v, i / L.FPS))
            old = p
    print("fastest camera: %d px in a frame, at %.2f s" % worst)
    # words: all boxes, four times a second
    seen, lo = set(), [9e9, 9e9, 9e9, 9e9]
    for t in np.arange(.1, T.duration, .25):
        r = T.run_at(t)
        t = float(t)
        if any(0 <= t - g < .2 for x in r.spans for g in (x[4] or ())):                 # "check. check.": a new word is larger for a few frames while it lands; look when it stands
            t = min(t + .2, r.t1 - .01)
        DR.LOG = []
        getattr(s, r.kind)(r, t) if r.kind != "board" else s.column(None, None, r, t)
        for w, x0, y0, x1, y1, a, v in DR.LOG:
            if v > .6 or a < .5:                        # still flying in or out
                continue
            m = (x0 - L.MX, y0 - L.MY, L.W0 - L.MX - x1, L.H0 - L.MY - y1)
            lo = [min(p, q) for p, q in zip(lo, m)]
            if min(m) < -10.5:
                k = (r.beats[0]["id"], w)
                if k not in seen:
                    fail(*k, "leaves the margin by %d px" % -min(m), "at %.2f s" % t)
                seen.add(k)
            if r.kind == "board" and x1 > L.EDGE - 4 and (r.beats[0]["id"], w, "edge") not in seen:
                seen.add((r.beats[0]["id"], w, "edge"))
                fail(r.beats[0]["id"], w, "runs under the board")
    DR.LOG = None
    print("words: smallest room inside the 5 %% margin: left %d, top %d, right %d, bottom %d px (a round letter or the bar of a t may stand up to 10 px out)" % tuple(lo))
    for r in T.runs:
        for line, _, t0, t1, grow in r.spans:
            if t1 - t0 < .7 + .20 * len(line.split()) and not grow:
                fail(r.beats[0]["id"], "'%s'" % line, "only %.1f s to read" % (t1 - t0))
            if len(line.split()) > 8:
                print("  note:", r.beats[0]["id"], "'%s'" % line, "is long, its letters get small")
    # time without anything new: cut, move, line, mark, camera
    ev = sorted({0.0, T.duration, *[r.t0 for r in T.runs], *[s.closer(r) for r in T.runs if r.kind == "shot" and s.closer(r)], *[q for r in T.runs for x in r.spans for q in x[2:3]], *[m["t"] for r in T.runs if r.kind == "board" for m in r.moves],
                 *[k["t0"] for r in T.runs if r.kind == "board" for k in r.marks], *[e[i] for r in T.runs if r.kind == "board" for e in r.ev for i in (0, 2) if r.t0 <= e[i] < r.t1]})
    d = np.diff(ev)
    print("longest time without a cut, move, line, mark or camera move: %.1f s" % d.max(), [(round(ev[i], 1), round(d[i], 1)) for i in np.argsort(-d)[:5]])
    use = {n: [r.t1 - r.t0 for r in T.runs if r.kind == "shot" and r.shot == n] for n in L.SHOT_NAMES}
    tot = sum(sum(v) for v in use.values())
    print("3D pictures: %.1f s, %.1f %% of the film" % (tot, 100 * tot / T.duration), {k: [round(q, 1) for q in v] for k, v in use.items()})
    if tot > .12 * T.duration and T.duration > 200:
        fail("3D pictures take more than 12 %")
    for r in T.runs:
        if r.kind == "shot" and r.t1 - r.t0 > 6.05:
            fail(r.beats[0]["id"], r.shot, "%.1f s, more than 6" % (r.t1 - r.t0))
    if T.runs[-1].kind not in ("black", "card"):
        fail("the film does not end on a black picture or a card: no end card")


def film(f, path, rng):
    T = TL.Timeline(path)
    nf = T.nf if rng is None else min(T.nf, round(rng[1] * L.FPS)) - round(rng[0] * L.FPS)
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)
    print("%s: %.1f MB |" % (f, Path(f).stat().st_size / 1e6), " | ".join(" ".join(str(s.get(k, "")) for k in ("codec_name", "width", "height", "r_frame_rate", "nb_read_packets", "duration")) for s in p["streams"]))
    v = next(s for s in p["streams"] if s["codec_type"] == "video")
    a = next((s for s in p["streams"] if s["codec_type"] == "audio"), None)
    if int(v["nb_read_packets"]) != nf:
        fail("frames:", v["nb_read_packets"], "instead of", nf)
    if a and abs(float(a["duration"]) - nf / L.FPS) > .1:
        fail("sound lasts", a["duration"], "s, picture", nf / L.FPS)
    if not a:
        print("  no sound in this file")
    w, h = 192, 108
    q = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(f), "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw, err = q.communicate()
    if err:
        fail("decoding:", err[:200])
    x = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
    high = np.percentile(x.reshape(len(x), -1), 99, axis=1)

    def longest(mask):
        best = cur = at = 0
        for i, m in enumerate(mask):
            cur = cur + 1 if m else 0
            if cur > best:
                best, at = cur, i
        return best / L.FPS, (at - best + 1) / L.FPS
    d, at = longest((high < 110) | (x.reshape(len(x), -1).mean(1) < 9))
    print("  darkest stretch (nothing bright in the picture): %.2f s at %.1f s" % (d, at))
    if d > 1.5:
        fail("dark for %.1f s at %.1f s" % (d, at))
    ch = np.abs(np.diff(x[::15], axis=0)).mean((1, 2))  # change over half a second
    d, at = longest(np.repeat(ch < .25, 15))
    print("  change in half a second: median %.1f grey levels, smallest %.2f; longest nearly still stretch %.1f s at %.1f s" % (np.median(ch), ch.min(), d, at))
    if d > 4:
        fail("still for %.1f s at %.1f s" % (d, at))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline")
    ap.add_argument("--film")
    ap.add_argument("--range")
    a = ap.parse_args()
    path = Path(a.timeline) if a.timeline else R.find()
    if a.film:
        film(a.film, path, [float(q) for q in a.range.split(",")] if a.range else None)
    else:
        plan(path)
    print("FAILED: %d" % len(bad) if bad else "ok")
    sys.exit(bool(bad))
