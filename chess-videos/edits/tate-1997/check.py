"""Checks on the edit and the finished files: moves, claims, timing, captions, light, sound, decoding, loop.

check.py            before a render (moves, claims, timing, captions, light)
check.py final      the files in edits/private and edits/out as well, plus contact sheets (one frame after every move);  check.py draft: sheets of the draft"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import board as BD                                      # noqa: E402
import plan as P                                        # noqa: E402
import render as R                                      # noqa: E402

F = {"song": P.ROOT / f"edits/private/{P.SLUG}.mp4", "b": P.ROOT / f"edits/private/short/{P.SLUG}-b.mp4", "silent": P.ROOT / f"edits/out/{P.SLUG}_silent.mp4", "sfx": P.ROOT / f"edits/out/{P.SLUG}_sfx.mp4"}


def moves():
    game = chess.pgn.read_game(open(P.PGN))
    assert not game.errors
    b = BD.Board.__new__(BD.Board)
    b.moves, b.final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, k, took = game.board(), 0, []
    line = [*game.mainline_moves()]
    for n in range(1, 78):
        mv = line[n - 1] if n <= P.LAST else bd.parse_san(P.LINE[n - P.LAST - 1])
        if bd.is_capture(mv):
            took.append((n, bd.san(mv), bd.piece_at(mv.to_square).symbol()))
        bd.push(mv)
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(b.t[k] + .001)
            assert pos == {s: p.symbol() for s, p in bd.piece_map().items()} and q is None, (n, mv)
            if k + 1 < len(b.moves):
                assert b.t[k + 1] - b.dur(k + 1) > b.t[k]
            k += 1
        if n == 48:
            assert not bd.pieces(chess.KNIGHT, chess.WHITE)
            print("after 24...Nxd5 White has no knight left")
        if n == 55:                                     # "stood in the open": no black pawn left on the files beside the king, f to g
            assert [chess.square_name(q) for q in bd.pieces(chess.PAWN, chess.BLACK) if chess.square_file(q) >= 5] == ["h7"]
        if n == P.LAST:
            end = bd.copy()
    assert k == len(b.moves) == 45 and bd.is_checkmate()
    g = np.diff(b.t)
    print("moves 17 to 36 (%d plies) and the line that was not played (6): legal, position = PGN after every one; %s, %s, %s" % (P.LAST - P.P0 + 1, *(game.headers[q] for q in ("Result", "Date", "Site"))))
    print("seconds between landings: min %.2f, median %.2f, max in the game %.2f" % (g.min(), np.median(g), g[:38].max()))
    assert g.min() >= .5
    print("captures:", took)
    d = {n: v for n, _, v in took}
    assert d[38] == "N" and d[48] == "N" and d[63] == "q"
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1))
    r = e.analyse(end, chess.engine.Limit(time=6))
    x = end.copy()
    x.pop()
    x.push_san("Qh6")
    print("36.Qg5: %s, %s | 36.Qh6 (databases): %s" % (r["score"].white(), end.variation_san(r["pv"]), e.analyse(x, chess.engine.Limit(time=4))["score"].white()))
    assert r["score"].white().mate() == 3
    e.quit()
    return b


def light(b):
    """while a piece flies and when it lands: how much lamp there is on both its squares and on both kings"""
    s = R.Show.__new__(R.Show)
    s.b = b
    low, dark = [], 0.0
    for i, m in enumerate(b.moves):
        for u in (.35, .7, 1.02):
            q = P.b_of(b.t[i] - b.dur(i) * (1 - u))
            L = s.lamp(q)
            two = min(L.at(*BD.sq_xy(m["a"])), L.at(*BD.sq_xy(m["b"])))
            ks = min(L.at(*BD.sq_xy(k)) for k, p in m["after"].items() if p in "kK")
            low.append((two, ks, m["san"], u))
    for f in np.arange(P.f_of(P.C1), P.NF):
        dark += s.lamp(P.b_of(f / P.FPS)).amb < .18
    print("light, 1 = full lamp: darkest move square %.2f (%s), darkest king %.2f (%s) | closed lamp for %.2f s in the whole film, mate board aside" % (
        min(low)[0], min(low)[2], min(low, key=lambda q: q[1])[1], min(low, key=lambda q: q[1])[2], sum((min(f[3], 98) - f[0]) * P.T for f in R.FOCUS[:3])))


def captions():
    from draw import width
    for s, x, size in [(q[0], q[1], q[3]) for c in R.CAPS for q in c[2]] + [(R.MATE[0], R.MATE[1], R.MATE[3]), (R.NOT, 58, 108), ("a grandmaster.", 60, 142), ("him anyway.", 60, 166), ("they feared", 60, 170), ("why was", 60, 190),
                                                                               ("feared?", 60, 210), ("he was never", 60, 158), ("the grandmaster", 60, 126), ("resigned.", 60, 220), ("his immortal", 60, 166)]:
        assert x >= 48 and x + width(s, size) <= 1024, (s, x + width(s, size))
    for s, a, b in (("he was never a grandmaster.", 0, 4), ("they feared him anyway.", 4, 7.6), ("1997. a grandmaster sat down. (move 17)", 9.0, 14.4), ("he gave away a knight.", 18.1, 23.9), ("then the other.", 33.7, 37.9), ("now the king stood in the open.", 47.2, 54.0), ("then he took the queen.", 61.7, 66.9),
                    ("the grandmaster resigned.", 76, P.C3 - .4), ("if black plays on: / not played", 82.9, 91.2), ("mate. / not played", P.MATE_B, P.C5), ("they call it his immortal game.", P.C5 + .3, 112), ("b: why was he so feared?", 0, 4), ("b: he was never a grandmaster.", 4, 7.6)):
        s_ = (b - a) * P.T
        print("  %-36s %5.2f s, on for %.2f s" % (s, P.t_of(a), s_))
        assert s_ >= 1.2
    assert (P.C5 - P.MATE_B) * P.T >= 3


def files():
    import librosa
    import pyloudnorm as pyln
    from engine2 import audio as A
    for n, f in F.items():
        q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)
        print("%s: %.1f MB, decode errors %d |" % (n, f.stat().st_size / 1e6, len(q.stderr.splitlines())),
              " | ".join(" ".join(str(s.get(k, "")) for k in ("codec_name", "width", "height", "r_frame_rate", "nb_frames", "duration", "pix_fmt")) for s in p["streams"]))
        assert not q.stderr
    pcm = lambda f: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
    mix = pcm(F["song"])
    src = librosa.load(str(P.SONG), sr=48000, mono=False, offset=P.SONG_IN - .5, duration=P.DUR + 1)[0].T.astype(np.float64)
    for t0 in (1, 6, 14, 22, 30, 38):
        a = mix[int(t0 * 48000):int((t0 + 2) * 48000)].mean(1)
        c0 = int((.5 + t0) * 48000)
        o = max(range(-400, 401), key=lambda o: float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))))
        s = src[c0 + o:c0 + o + len(a)].mean(1)
        g = np.dot(a, s) / np.dot(s, s)
        print("  song at %2d s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, o / 48, 20 * np.log10(g), 20 * np.log10(np.std(a - g * s) / np.std(a))))
    tp = [A._true_peak_db(mix), A._true_peak_db(pcm(F["b"]))]
    print("  %.2f LUFS, true peak %.2f / %.2f dBTP | the film starts at %.3f s of the song in both versions" % (pyln.Meter(48000).integrated_loudness(mix), *tp, P.SONG_IN))
    assert max(tp) <= -1


def pictures(f, tag=""):
    import cv2
    w, h = 270, 480
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    assert len(v) == P.NF, (len(v), P.NF)
    d = lambda a, b: float(np.abs(v[a].astype(np.float32) - v[b].astype(np.float32)).mean())
    m = np.array([d(i, i + 1) for i in range(len(v) - 1)])
    l = v.mean((1, 2, 3))
    print("frames %d | loop: last against first %.2f grey levels | change per frame: median %.2f, still frames (< 0.4): %d | first frame %.0f of 255, darkest %.0f at %.2f s" % (len(v), d(-1, 0), np.median(m), int((m < .4).sum()), l[0], l.min(), l.argmin() / P.FPS))
    cells = []
    for q in P.game()[0]:
        c = v[min(P.NF - 1, int(np.ceil(P.f_of(q["land"]) - .5)) + 1)].copy()
        cv2.putText(c, f"{(q['ply'] + 1) // 2}{'.' if q['ply'] % 2 else '...'}{q['san']}", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 80, 255), 2, cv2.LINE_AA)
        cells.append(c)
    while len(cells) % 12:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(P.BUILD / f"stills/check_moves{tag}.jpg"), np.vstack([np.hstack(cells[k:k + 12]) for k in range(0, len(cells), 12)]))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / f"stills/check_sheet{tag}.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    b = moves()
    light(b)
    captions()
    if "final" in sys.argv:
        files()
        pictures(F["song"])
    if "draft" in sys.argv:
        pictures(P.BUILD / "draft.mp4", "_draft")
