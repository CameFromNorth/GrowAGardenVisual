"""Checks.   check.py: the game, every claim, the words, who is in the picture   |   check.py final: the finished files as well"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402

F = dict(song=P.ROOT / "edits/private/eight-in-a-row.mp4", sfx=P.ROOT / "edits/out/eight-in-a-row_sfx.mp4", silent=P.ROOT / "edits/out/eight-in-a-row_silent.mp4")


def mates(b):
    out = []
    for m in b.legal_moves:
        s = b.san(m)
        b.push(m)
        if b.is_checkmate():
            out.append(s)
        b.pop()
    return out


def claims():
    g = chess.pgn.read_game(open(P.PGN))
    mv, b = P.moves(), chess.Board()
    ms = list(g.mainline_moves())
    assert len(ms) == len(mv) == 63 and all(x["beat"] < y["beat"] for x, y in zip(mv, mv[1:]))
    refused, falls, at = 0, [], {}
    for r, m in zip(mv, ms):
        assert b.san(m) == r["san"]
        if b.turn and len(b.move_stack) >= 34:
            q = mates(b)
            assert sorted(q) == sorted(mv[len(b.move_stack) - 1]["mate_in_one"])
            if q and r["ply"] != 63:
                refused += 1
                assert r["san"] not in q
        if r["ply"] > 34 and b.is_capture(m):
            falls.append(chess.square_name(m.to_square))
        b.push(m)
        if r["ply"] > 34 and r["ply"] % 2:
            assert b.is_check() and b.legal_moves.count() == (1 if r["ply"] < 63 else 0)
        at[r["ply"]] = b.copy()
    assert b.is_checkmate() and refused == 12 == len(P.tags(mv)) and sorted(falls) == P.MEN
    assert not [s for s in chess.SquareSet(chess.BB_RANK_7) if b.piece_at(s) and not b.piece_at(s).color]
    x = at[36].copy()
    x.push_san("Rg3")                                   # the ghost at 119.3
    assert x.is_checkmate()
    x = at[34].copy()                                   # "only he / stopped the mate.": without him Qxg2 is mate, with him it is not
    x.turn = chess.BLACK
    assert not mates(x)
    x.remove_piece_at(chess.G3)
    assert mates(x) == ["Qxg2#"]
    c = b.copy()                                        # the crosses at 148
    k = chess.G8
    c.remove_piece_at(k)
    assert all(c.is_attacked_by(True, s) for s in (chess.F7, chess.G7, chess.H7)) and c.is_attacked_by(True, k) and b.is_attacked_by(True, chess.H8)
    print("63 legal plies, mate; mate in one refused %d times; fallen %s; the seventh rank is empty; Rg3 at the ghost is mate; only the rook on g3 stops Qxg2 mate; f7 g7 h7 covered" % (refused, " ".join(falls)))


def words():
    for b0, b1, lines, where in P.WORDS:
        last = b1 - (b0 + (.5 if len(lines) > 1 and b1 - b0 > 1.4 else 0))
        print("  %6.2f  %.2f s, last line %.2f s  %s" % (b0, (b1 - b0) * P.T, last * P.T, " / ".join(x[0] for x in lines)))
    drawn = sum((b1 - b0) * h / P.H for _, b0, b1, _, h in P.STRIPS) + P.VOLLEY[1] - P.VOLLEY[0]
    print("drawn pictures: %.1f %% of the picture area over the film; the full picture insert alone %.1f %% of the time" % (100 * drawn / (P.B1 - P.B0), 100 * (P.VOLLEY[1] - P.VOLLEY[0]) / (P.B1 - P.B0)))


def seen():
    """from 118 to 144 rook, king and bishop are in the picture, and no strip lies on rook or king"""
    import board as BD
    import render as R
    bd = BD.Board()
    bad = 0
    for i in range(int(P.f_of(118)) + 1, int(P.f_of(144))):
        b = P.b_of(i / P.FPS)
        cam = R.camera(b)
        k = sum(t <= i / P.FPS for t in bd.t) - 1
        hx, hy, _ = bd.hero_at(i / P.FPS)
        ys = [yc - h / 2 for _, b0, b1, yc, h in P.STRIPS if b0 <= b < b1]
        for x, y in ((hx, hy), BD.sq_xy(chess.H8), BD.sq_xy(chess.G8), BD.sq_xy(chess.F6)):
            sx, sy = cam.pt(x, y)
            if not (20 < sx < 1060 and 420 < sy < 1600) or any(sy > q + 10 for q in ys):
                bad += 1
                print("   beat %.2f: %.0f %.0f outside or under a strip" % (b, sx, sy)) if bad < 8 else None
    print("rook, king and bishop always in the picture" if not bad else "PROBLEM: %d places" % bad)


def files():
    import librosa
    import pyloudnorm as pyln
    from engine2 import audio as A
    for n, f in F.items():
        q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)
        print("%s: %.1f MB, decode errors %d |" % (n, f.stat().st_size / 1e6, len(q.stderr.splitlines())),
              " | ".join(" ".join(str(s.get(k, "")) for k in ("codec_name", "width", "height", "r_frame_rate", "nb_frames", "duration", "color_space")) for s in p["streams"]))
        assert not q.stderr
    k = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time,size", "-of", "csv=p=0", str(F["song"])], capture_output=True, text=True).stdout.split()
    k = np.array([[float(v) for v in x.strip(",").split(",")[:2]] for x in k])
    k = k[np.argsort(k[:, 0]), 1] / 1000
    print("  kB per frame: median %.0f, last ten %s" % (np.median(k), k[-10:].round().astype(int)))
    pcm = lambda f, *a: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", *a, "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
    mix = pcm(F["song"])
    src, _ = librosa.load(str(P.SONG), sr=48000, mono=False)
    src = src.T.astype(np.float64)
    for t0 in (1, 9, 18, 27, 34, 44):
        a = mix[int(t0 * 48000):int((t0 + 2) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        best = max((float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))), o) for o in range(-400, 401))
        s = src[c0 + best[1]:c0 + best[1] + len(a)].mean(1)
        g = np.dot(a, s) / np.dot(s, s)
        print("  song at %2d s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, best[1] / 48, 20 * np.log10(g), 20 * np.log10(np.std(a - g * s) / np.std(a))))
    print("  song version: %.2f LUFS, true peak %.2f dBTP | sfx version: true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), A._true_peak_db(mix), A._true_peak_db(pcm(F["sfx"]))))
    assert A._true_peak_db(mix) <= -1


def pictures():
    import cv2
    w, h = 270, 480
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(F["song"]), "-vf", f"scale={w}:{h}:flags=area+accurate_rnd+full_chroma_int", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    assert len(v) == P.NF
    d = lambda a, b: float(np.abs(v[a].astype(np.float32) - v[b].astype(np.float32)).mean())
    print("frames: %d | loop: last against first %.2f grey levels (first against second %.2f)" % (len(v), d(-1, 0), d(0, 1)))
    m = np.array([d(i, i + 1) for i in range(len(v) - 1)])
    print("picture change per frame: median %.2f, still frames (< 0.4): %d" % (np.median(m), int((m < .4).sum())))
    game = P.moves()
    cells = []
    for q in game:
        c = v[min(P.NF - 1, int(np.ceil(P.f_of(q["beat"]) - .5)) + 1)].copy()
        cv2.putText(c, f"{q['i'] // 2 + 1}{'.' if q['i'] % 2 == 0 else '...'}{q['san']}", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 220), 2, cv2.LINE_AA)
        cells.append(c)
    while len(cells) % 12:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(P.BUILD / "stills/check_moves.png"), np.vstack([np.hstack(cells[k:k + 12]) for k in range(0, len(cells), 12)]))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.png"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    claims()
    words()
    seen()
    if "final" in sys.argv:
        files()
        pictures()
