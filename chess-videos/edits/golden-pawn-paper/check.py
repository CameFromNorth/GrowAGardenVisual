"""check.py: moves, claims, reading times, how often something happens.   check.py draft | final: the files as well"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import plan as P                                        # noqa: E402
import render as R                                      # noqa: E402

F = dict(song=P.ROOT / f"edits/private/{P.NAME}.mp4", sfx=P.ROOT / f"edits/out/{P.NAME}_sfx.mp4", silent=P.ROOT / f"edits/out/{P.NAME}_silent.mp4")


def moves():
    s = R.Show.__new__(R.Show)
    s.moves, s.final, s.pos = P.game()
    s.t = [P.t_of(m["land"]) for m in s.moves]
    g = chess.pgn.read_game(open(P.PGN))
    b, sq, his, took, boards = g.board(), chess.E2, [], {}, [g.board()]
    sym = lambda x: {q: p.symbol() for q, p in x.piece_map().items()}
    for i, m in enumerate(g.mainline_moves(), 1):
        cap = b.piece_at(m.to_square)
        if m.from_square == sq:
            his.append((i, b.san(m)))
            sq = m.to_square
        if b.turn and 24 < i < 35 and i != 35:
            assert not [x for x in b.legal_moves if x.from_square == chess.F7], i
        took[i] = cap.symbol() if cap else ""
        b.push(m)
        boards.append(b.copy())
        if i in P.LAND:
            pos, k, _ = s.state(P.t_of(P.LAND[i]) + .001)
            assert k is None and pos == sym(b), i
    for q, n in P.SHEETS.items():
        pos, k, _ = s.state(P.t_of(q) + .001)
        assert k is None and pos == sym(boards[2 * n]), n
    assert i == 37 and b.is_checkmate() and b.fen() == s.final.fen()
    print("shown: 1.e4 e5, the positions after moves 2-8 on %d sheets, then every ply from 9.Nxf7 to 19.Bxd6 mate; board = PGN each time" % len(P.SHEETS))
    print("his moves:", his)
    assert [n for n, _ in his] == [1, 19, 21, 23, 35] and took[23] == "r" and took[36] == "Q" and boards[33].piece_at(chess.E8).symbol() == "Q"
    assert set(P.COUNT.values()) == set(range(2, 10))
    print("after 1.e4 he waits through the 8 moves 2-9 (the counter shows exactly these); 10.e5 11.e6 12.exf7 takes a rook; no legal move on f7 at moves 13-17; taken by the next move")
    assert [chess.square_name(q) for q in b.checkers()] == ["f1", "d6"]
    d = b.copy()
    d.set_piece_at(chess.F7, chess.Piece.from_symbol("P"))
    assert not d.is_checkmate()
    for q in np.arange(80, 89.9, .5):                   # the ring: the king stands on f8, straight in front of him
        pos, k, _ = s.state(P.t_of(q))
        assert pos[chess.F8] == "k" and pos[chess.F7] == "P" and (k is None or s.moves[k]["a"] not in (chess.F8, chess.F7))
    print("while the ring is round him the king stands on f8 and blocks the pawn on f7")
    print("double check from f1 and d6, both lines end at f8; with a pawn still on f7 it would not be mate:", [d.san(x) for x in d.legal_moves])
    fell = [(n, t) for n, t in took.items() if t and n <= 18]
    print("the others that fell up to 9...Rxf7:", fell)
    return s


def times():
    groups = {}
    for w in P.WORDS:
        groups.setdefault(w[1], []).append(w)
    for b1, ws in groups.items():
        on = max(max(w[0] for w in ws) + .2, P.B0)
        d = (min(b1, P.CLOSE if b1 > 108 else 999) - on) * P.BEAT
        print("  %-52s complete %5.2f-%5.2f s: %.2f s" % (" / ".join(w[2] for w in ws), P.t_of(on), P.t_of(b1), d))
        assert d >= 1.2
    ev = sorted([P.t_of(b) for b in [*P.LAND.values(), *P.COUNT, P.RIP1, P.RIP2, P.SHUT, P.CLOSE, 31, 80, *[w[0] for w in P.WORDS if w[0] > 30]]] + [0, P.DUR])
    e = np.array(ev)
    print("  longest time without something new: %.2f s up to 11 s, %.2f s in the whole film | mate at %.2f s, film ends %.2f s later" % (np.diff(e[e <= 11.2]).max(), np.diff(e).max(), P.t_of(108), P.DUR - P.t_of(108)))
    assert np.diff(e).max() < 2


def files(s):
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
        gs.append((round(o / 48, 2), round(float(20 * np.log10(g)), 2)))
    print("  song every 4 s (offset ms, gain dB):", gs)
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
    print("frames %d | last against first %.2f grey levels" % (len(v), d(-1, 0)))
    c = [v[min(P.NF - 1, int(P.f_of(q["land"])) + 5)] for q in s.moves]
    c += [v[int(P.f_of(b)) + 6] for b in P.SHEETS]
    c += [np.zeros_like(c[0])] * (-len(c) % 10)
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(c[k:k + 10]) for k in range(0, len(c), 10)]))
    pick = np.linspace(0, len(v) - 1, 50).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 50, 10)]))


if __name__ == "__main__":
    s = moves()
    times()
    if "final" in sys.argv:
        files(s)
    if "draft" in sys.argv:
        sheet(P.BUILD / "draft.mp4", s)
