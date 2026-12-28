"""Checks on the edit and the finished files: moves, claims, timing, captions, sound, decoding, loop.

check.py            before a render (moves, claims, timing, captions)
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

F = {"song": P.ROOT / f"edits/private/short/{P.SLUG}.mp4", "silent": P.ROOT / f"edits/out/{P.SLUG}_silent.mp4", "sfx": P.ROOT / f"edits/out/{P.SLUG}_sfx.mp4"}


def moves():
    game = chess.pgn.read_game(open(P.PGN))
    assert not game.errors
    b = BD.Board.__new__(BD.Board)
    b.moves, b.final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, k, took, ev = game.board(), 0, [], {}
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1))
    for n, mv in enumerate(game.mainline_moves(), 1):
        if n == 48:                                     # "topalov took the first": he did not have to
            ev = {bd.san(m): e.analyse(bd, chess.engine.Limit(time=2), root_moves=[m])["score"].white().score() for m in bd.legal_moves if bd.san(m) in ("cxd4", "Kb6")}
        if n == 50:
            print("25.Re7+ offers the second rook: 25...Qxe7 is legal:", chess.Move.from_uci("d6e7") in bd.legal_moves)
        if n == P.KEY:
            assert not bd.gives_check(mv) and not bd.is_capture(mv)
        if bd.is_capture(mv) and n >= P.P0:
            took.append((n, bd.san(mv), bd.piece_at(mv.to_square).symbol()))
        bd.push(mv)
        if n in P.LAND:                                 # what the renderer puts on the squares right after the landing
            pos, q, _ = b.state(b.t[k] + .001)
            assert pos == {s: p.symbol() for s, p in bd.piece_map().items()} and q is None, (n, mv)
            if k + 1 < len(b.moves):
                assert b.t[k + 1] - b.dur(k + 1) > b.t[k]
            k += 1
    assert k == len(b.moves) == 31 and not bd.is_game_over()
    g = np.diff(b.t)
    print("moves 24 to 39.Qxh8 (31 plies): legal, position = PGN after every one; %s, %s, %s" % tuple(game.headers[q] for q in ("Result", "Date", "Site")))
    print("seconds between landings: min %.2f, median %.2f, before 36.Bf1 %.2f" % (g.min(), np.median(g), g.max()))
    print("captures:", took)
    d = {n: v for n, _, v in took}
    assert d[48] == "R" and d[75] == "q" and d[77] == "r"
    print("in centipawns for White: after 24...cxd4 %s, after 24...Kb6 %s | final position %s: no forced mate is shown" % (ev["cxd4"], ev["Kb6"], e.analyse(bd, chess.engine.Limit(time=6))["score"].white()))
    e.quit()
    print("the king:", " ".join(chess.square_name(s) for _, s in P.path(b.moves)))
    assert [chess.square_name(s) for _, s in P.path(b.moves)] == "a7 b6 a5 a4 a3 b4 c3 d2 d1".split()
    j = json.load(open(P.BUILD / "game.json"))          # the 3D picture: the position after 44.Qa7
    assert {int(q): v for q, v in j["final"].items()} == {q: v.symbol() for q, v in bd.piece_map().items()} and [chess.square_name(q) for q in j["path"]][-2:] == ["d1", "e1"]
    assert P.LAST - P.DECISION == 10                    # 39.Qxh8 to 44.Qa7: five moves of each side
    print("the 3D picture shows the position after 44.Qa7, 5 moves after 39.Qxh8, and his last step to e1")
    assert [v for n, _, v in took if v == "R"] == ["R", "R"]
    print("both white rooks were taken: 24...cxd4 and 37...Rxd7")
    # ---- what the viewer data ask for
    new = [0.0, P.t_of(R.S.Hook.HIT), P.t_of(P.C1)] + [P.t_of(c[0] + .3) for c in R.CAPS] + b.t + [P.t_of(e[1]) for e in R.EVENTS]
    new = sorted(q for q in new if q <= 11.8)
    gap = np.diff(new)
    print("hook %.2f s | 24.Rxd4 taken at %.2f s, the king runs at %.2f s" % (P.t_of(P.C1), b.t[1], b.t[3]))
    print("longest gap without something new up to 11 s: %.2f s, at %.2f s (between %d events)" % (gap.max(), new[int(gap.argmax())], len(new)))
    print("from the last decision (39.Qxh8, %.2f s) to the end: %.2f s, of it the last scene %.2f s" % (b.t[-1], P.DUR - b.t[-1], P.DUR - P.t_of(P.C2)))
    assert gap.max() <= 1.3 and P.t_of(P.C1) <= 2.5 and P.DUR - P.t_of(P.C2) <= 2.5 and b.t[24] - b.t[23] <= 1.2


def captions():
    from draw import width
    for s, x, size in [(q[0], q[1], q[3]) for c in R.CAPS for q in c[2]] + [("kasparov", 60, 214), ("gave away", 60, 190), ("both rooks.", 60, 176), ("5 moves later", 60, 112), ("topalov", 60, 226), ("resigned.", 60, 220), ("the king never", 60, 142), ("came home.", 60, 172)]:
        assert x >= 48 and x + width(s, size) <= 1024, (s, x + width(s, size))
    for s, a, b in (("kasparov gave away both rooks.", 0, 4.7), ("topalov took the first. (move 24)", 5.7, 9.9), ("now his king had to run.", 11.4, 15.9), ("it ran across the whole board.", 30.9, 38.5), ("then one quiet move.", 44.6, 47.7),
                    ("the queen fell, then the rook.", 48.8, 52.3), ("5 moves later topalov resigned.", P.C2 + .15, P.WAY), ("the king never came home.", P.WAY, 58)):
        s_ = (b - a) * P.T
        print("  %-36s %5.2f s, on for %.2f s" % (s, P.t_of(a), s_))
        assert s_ >= 1.2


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
    for t0 in (1, 5, 9, 14, 19, 24):
        a = mix[int(t0 * 48000):int((t0 + 2) * 48000)].mean(1)
        c0 = int((.5 + t0) * 48000)
        o = max(range(-400, 401), key=lambda o: float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))))
        s = src[c0 + o:c0 + o + len(a)].mean(1)
        g = np.dot(a, s) / np.dot(s, s)
        print("  song at %2d s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, o / 48, 20 * np.log10(g), 20 * np.log10(np.std(a - g * s) / np.std(a))))
    tp = [A._true_peak_db(mix), A._true_peak_db(pcm(F["sfx"]))]
    print("  %.2f LUFS, true peak %.2f dBTP (sfx version %.2f) | the film starts at %.3f s of the song" % (pyln.Meter(48000).integrated_loudness(mix), *tp, P.SONG_IN))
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
    moves()
    captions()
    if "final" in sys.argv:
        files()
        pictures(F["song"])
    if "draft" in sys.argv:
        pictures(P.BUILD / "draft.mp4", "_draft")
