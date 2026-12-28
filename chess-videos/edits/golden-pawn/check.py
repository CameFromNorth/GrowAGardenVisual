"""check.py: moves, claims, reading times, words against pieces.   check.py final: the finished files as well"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import draw as D                                        # noqa: E402
import plan as P                                        # noqa: E402
import render as R                                      # noqa: E402

F = dict(song=P.ROOT / f"edits/private/{P.NAME}.mp4", sfx=P.ROOT / f"edits/out/{P.NAME}_sfx.mp4", silent=P.ROOT / f"edits/out/{P.NAME}_silent.mp4")


def show():
    s = R.Show.__new__(R.Show)
    s.moves, s.final = P.game()
    s.t = [P.t_of(m["land"]) for m in s.moves]
    return s


def moves(s):
    g = chess.pgn.read_game(open(P.PGN))
    b, sq, his, took = g.board(), chess.E2, [], []
    for i, m in enumerate(g.mainline_moves(), 1):
        cap = b.piece_at(m.to_square)
        if m.from_square == sq:
            his.append((i, b.san(m)))
            sq = m.to_square
        if b.turn and sq == chess.F7:
            assert not [x for x in b.legal_moves if x.from_square == chess.F7] or i == 35
        took.append((i, cap.symbol() if cap else ""))
        b.push(m)
        pos, k, _ = s.state(s.t[i - 1] + .001)          # what stands on the board right after the landing
        assert k is None and pos == {q: p.symbol() for q, p in b.piece_map().items()}, i
    assert i == 37 and b.is_checkmate() and b.fen() == s.final.fen()
    gap = np.diff(s.t)
    print("37 plies, legal, board = PGN after every one, mate; seconds between landings %.2f-%.2f, median %.2f" % (gap.min(), gap.max(), np.median(gap)))
    print("his moves:", his)
    assert [n for n, _ in his] == [1, 19, 21, 23, 35] and dict(took)[23] == "r"
    print("one move, then none until move 10 | 10.e5 11.e6 12.exf7: three steps, the third takes a rook | f7: no legal move for him before moves 13-17")
    c = chess.pgn.read_game(open(P.PGN)).board()
    ms = list(g.mainline_moves())
    for m in ms[:32]:
        c.push(m)
    assert not [x for x in c.legal_moves if x.from_square == chess.F7]
    c.push(ms[32]), c.push(ms[33])
    assert [c.san(x) for x in c.legal_moves if x.from_square == chess.F7 and x.promotion == chess.QUEEN] == ["fxe8=Q+"]
    print("before 17.Qe8+ he cannot move, after 17...Rxe8 he can take on e8 | he is taken by the very next move:", dict(took)[36] == "Q")
    assert dict(took)[36] == "Q" and [chess.square_name(q) for q in b.checkers()] == ["f1", "d6"]
    d = b.copy()
    d.set_piece_at(chess.F7, chess.Piece.from_symbol("P"))
    assert not d.is_checkmate()
    print("double check from f1 and d6; with a pawn still on f7 it would not be mate:", [d.san(x) for x in d.legal_moves])
    print("others that fell before 10.e5:", [t for t in took[:18] if t[1]])


def words(s):
    for b0, b1, ls in P.CAPS:
        for q, size, base, gold, on in ls:
            w = D.line(q, size)[3]
            assert W0 <= 540 - w / 2 and 540 + w / 2 <= 1020 and base - size > 100 and base + .25 * size < 600, (q, w)
        a = max(max(l[4] for l in ls) + .3, P.B0)
        print("  %-52s %5.2f-%5.2f s, whole for %.2f s" % (" / ".join(l[0] for l in ls), P.t_of(max(b0, P.B0)), P.t_of(b1), (b1 - a) * P.BEAT))
        assert (b1 - a) * P.BEAT >= 1.1
    low, H_ = 9e9, dict(pawn=.76, knight=.91, bishop=.98, rook=.94, queen=1.05, king=1.10)
    for i in range(int(P.f_of(P.C1 + 2)), P.NF):
        b = P.b_of((i + .5) / P.FPS)
        L = [l for b0, b1, ls in P.CAPS for l in ls if b0 <= b < b1 and b > l[4]]
        if not L or P.CROWN0 <= b < P.CROWN1 + .8 or b >= P.C4 or b > 119.2:
            continue
        c, bottom = s.cam(b), max(l[2] + (.22 if set("gpqy,") & set(l[0]) else .02) * l[1] for l in L)
        pos, k, u = s.state(P.t_of(b))
        for q, p in pos.items():
            x, y = R.sq_xy(q)
            if k is not None and q == s.moves[k]["a"]:
                x, y, z = s.where(s.moves[k], u)
                y -= z * R.SQ
            X, Y = c.pt(x, y)
            if -60 < X < 1140:
                low = min(low, Y - H_[D.KIND[p.lower()]] * R.PX * c.z - bottom)
    print("  smallest gap between words and a piece: %.0f px" % low)
    assert low > 0


W0 = 60


def files(s):
    import cv2
    import pyloudnorm as pyln
    from engine2 import audio as A
    import sound
    for n, f in F.items():
        q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)
        print("%s: %.1f MB, decode errors %d |" % (n, f.stat().st_size / 1e6, len(q.stderr.splitlines())), " | ".join(" ".join(str(x.get(k, "")) for k in ("codec_name", "width", "height", "r_frame_rate", "nb_frames", "duration")) for x in p["streams"]))
        assert not q.stderr and f.stat().st_size < 60e6 and int(p["streams"][0]["nb_frames"]) == P.NF
    pcm = lambda f: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
    mix, src = pcm(F["song"]), sound.song(0, 200)
    gs = []
    for t0 in range(1, int(P.DUR) - 2, 4):
        a, c0 = mix[t0 * 48000:(t0 + 2) * 48000].mean(1), int((P.SONG_IN + t0) * 48000)
        o = max(range(-300, 301), key=lambda o: float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))))
        q = src[c0 + o:c0 + o + len(a)].mean(1)
        g = np.dot(a, q) / np.dot(q, q)
        gs.append((round(o / 48, 2), round(20 * np.log10(g), 2), round(20 * np.log10(np.std(a - g * q) / np.std(a)))))
    print("  song every 4 s (offset ms, gain dB, rest dB):", gs)
    assert np.ptp([g[1] for g in gs]) < .3 and np.ptp([g[0] for g in gs]) < 1
    tp = A._true_peak_db(mix), A._true_peak_db(pcm(F["sfx"]))
    print("  %.2f LUFS, true peak %.2f dBTP | without song: true peak %.2f dBTP | song starts at %.3f s" % (pyln.Meter(48000).integrated_loudness(mix), *tp, P.SONG_IN))
    assert max(tp) <= -1
    sheet(F["song"], s)


def sheet(f, s):
    import cv2
    w, h = 216, 384
    v = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vf", f"scale={w}:{h}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout, np.uint8).reshape(-1, h, w, 3)
    d = lambda a, b: float(np.abs(v[a].astype(np.float32) - v[b]).mean())
    m = np.array([d(i, i + 1) for i in range(len(v) - 1)])
    print("frames %d | last against first %.2f grey levels | change per frame: median %.2f, still frames %d" % (len(v), d(-1, 0), np.median(m), (m < .25).sum()))
    c = [v[min(P.NF - 1, int(P.f_of(q["land"])) + 4)] for q in s.moves] + [v[0]] * 3
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(c[k:k + 10]) for k in range(0, 40, 10)]))
    pick = np.linspace(0, len(v) - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    s = show()
    moves(s)
    words(s)
    if "final" in sys.argv:
        files(s)
    if "draft" in sys.argv:
        sheet(P.BUILD / "draft.mp4", s)
