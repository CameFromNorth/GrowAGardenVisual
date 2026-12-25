"""check the finished films against the plan, the game and the song:  python check.py [private.mp4 sfx.mp4 silent.mp4]"""
import json
import math
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np
from scipy.signal import correlate, resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P
from sound import SR, song

bad = []


def ok(name, cond, info=""):
    print("ok  " if cond else "FAIL", name, info)
    if not cond:
        bad.append(name)


def placement(b):
    """what the statues show at beat b -> board part of the FEN"""
    B = chess.Board(None)
    for i, ch in P.G.kind.items():
        x, _, hit = P.pose(i, b)
        if hit is None:
            q = chess.square(int(round(x[0] + 3.5)), int(round(x[1] + 3.5)))
            assert B.piece_at(q) is None, (i, b)
            assert abs(x[2]) < 1e-9
            B.set_piece_at(q, chess.Piece.from_symbol(ch))
    return B.board_fen()


board = chess.Board()
ok("start position", placement(11.0) == board.board_fen())
ok("33 plies", len(P.G.plies) == 33)
for p, m in enumerate(P.G.plies, 1):
    assert m in board.legal_moves
    board.push(m)
    if placement(P.LAND[p] + .001) != board.board_fen():
        ok(f"ply {p}", False)
ok("statues stand on the squares of the PGN after every ply", True, " ".join(P.G.san[p] for p in range(1, 34)))
ok("mate", board.is_checkmate(), board.fen())
b = chess.Board()
for m in P.G.plies[:31]:
    b.push(m)
ok("16...Nxb8 is the only legal move", b.legal_moves.count() == 1)
grid = {p: 11 + p for p in range(1, 31)} | {31: 44, 32: 45, 33: 48}
ok("every landing within half a frame of its beat", all(abs(P.LAND[p] - grid[p]) * P.SEC <= .5 / 30 + 1e-9 for p in grid))
v = dict(p=1, n=3, b=3, r=5, q=9)
caps = []
b = chess.Board()
for p, m in enumerate(P.G.plies, 1):
    if b.is_capture(m):
        caps.append(f"{(p + 1) // 2}{'.' if p % 2 else '...'}{b.san(m)} takes {b.piece_at(m.to_square).symbol()}")
    b.push(m)
print("     captures:", "; ".join(caps))
print("     moves shown for", {round((P.LAND[p + 1] - P.LAND[p]) * P.SEC, 2) for p in range(1, 30)}, "s each; longest rest of a statue before the next move",
      round(min((P.LAND[p + 1] - P.DUR[p + 1] - P.LAND[p]) * P.SEC for p in range(1, 30)), 2), "s at least")


def probe(f):
    q = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(f)], capture_output=True, check=True).stdout)
    return q["streams"], q["format"]


def audio(f):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)


def peak(x):
    return 20 * math.log10(max(np.abs(resample_poly(x[:, c], 4, 1)).max() for c in (0, 1)))


for k, f in enumerate(sys.argv[1:]):
    print(f)
    st, fm = probe(f)
    vs = next(s for s in st if s["codec_type"] == "video")
    size = (vs["width"], vs["height"])
    ok("picture", vs["codec_name"] == "h264" and vs["pix_fmt"] == "yuv420p" and vs["r_frame_rate"] == "30/1" and size[0] * 16 == size[1] * 9, f"{size} {vs['pix_fmt']} {vs['r_frame_rate']}")
    ok("frame count", int(vs["nb_read_frames"]) == P.N, vs["nb_read_frames"])
    e = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
    ok("decodes without errors", e.returncode == 0 and not e.stderr.strip(), e.stderr[:200])
    if k == 2:
        ok("no sound stream", all(s["codec_type"] != "audio" for s in st))
        continue
    x = audio(f)
    ok("true peak at most -1 dB", peak(x) <= -1.0, f"{peak(x):.2f} dB")
    if k == 0:
        s = song()
        n = min(len(s), len(x))
        c = correlate(x[:SR * 8, 0], s[:SR * 8, 0], "full", "fft")
        lag = int(np.argmax(c) - (SR * 8 - 1))
        ok("song starts where it should", abs(lag) <= 48, f"offset {lag / SR * 1000:.2f} ms")
        a, z = (x[lag:], s) if lag >= 0 else (x, s[-lag:])
        n = min(len(a), len(z))
        a, z = a[:n], z[:n]
        g = []
        w = 2 * SR
        for i in range(0, n - w, w):
            q = z[i:i + w].ravel()
            g.append((a[i:i + w].ravel() @ q) / (q @ q))
        g = np.array(g)
        want = float((P.OUT / "gain.txt").read_text())
        ok("one constant gain, no cut, no change of speed", np.ptp(20 * np.log10(g)) < .35, f"gain {20 * np.log10(g.min()):.2f} .. {20 * np.log10(g.max()):.2f} dB, wanted {20 * math.log10(want):.2f}")
        rest = a - z * want
        r = lambda q: 20 * math.log10(np.sqrt((q ** 2).mean()))
        ok("effects well below the song", r(z * want) - r(rest) > 10, f"song {r(z * want):.1f} dB, everything else {r(rest):.1f} dB")
print("ALL GOOD" if not bad else f"FAILED: {bad}")
