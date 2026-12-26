"""check.py: moves, claims (Stockfish), captions.   check.py final: the finished files too, and two contact sheets in build/.../stills"""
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

F = dict(song=P.ROOT / f"edits/private/{P.NAME}.mp4", silent=P.ROOT / f"edits/out/{P.NAME}_silent.mp4", sfx=P.ROOT / f"edits/out/{P.NAME}_sfx.mp4")


MOVES = """e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5 Nxb5 cxb5 Bxb5+ Nbd7 O-O-O Rd8 Rxd7 Rxd7 Rd1 Qe6
Bxd7+ Nxd7 Qb8+ Nxb8 Rd8#""".split()                    # typed in from the printed score, apart from the PGN file


def moves():
    g = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd, at, got = g.board(), {}, []
    for n, mv in enumerate(g.mainline_moves(), 1):
        assert mv in bd.legal_moves
        if n == min(P.LAND):                            # the first frame shows the position before the first ply
            assert b.state(0)[0] == {s: p.symbol() for s, p in bd.piece_map().items()}
        got.append((bd.san(mv), bd.is_capture(mv) and bd.piece_at(mv.to_square).symbol()))
        bd.push(mv)
        at[n] = bd.copy()                               # the position after ply n
        if n not in P.LAND:
            continue
        pos, q, _ = b.state(b.t[n - min(P.LAND)] + .001)          # what the renderer puts on the squares right after the landing
        assert pos == {s: p.symbol() for s, p in bd.piece_map().items()} and q is None, (n, mv)
    assert [s for s, _ in got] == MOVES and MOVES[14:] == [m["san"] for m in b.moves] and sorted(P.LAND) == list(range(15, 34)) and bd.fen() == final.fen()
    gaps = np.diff(b.t)
    print("moves: PGN = the known score, legal; shown: 19 plies, 8.Nc3 to 17.Rd8#, without a gap; %s, %s, %s - %s, %s" % (g.headers["Event"], g.headers["Date"], g.headers["White"], g.headers["Black"], g.headers["Result"]))
    print("seconds between landings: min %.2f; without the two walks max %.2f; flight times %.2f-%.2f" % (
        gaps.min(), max(v for v in gaps if v < 3), min(b.dur(i) for i in range(19)), max(b.dur(i) for i in range(19))))
    assert gaps.min() >= .5
    assert bd.is_checkmate() and bd.fullmove_number == 17 and bd.ply() == 33
    print("'mate. in 17 moves.': 17.Rd8 is checkmate; the king on e8 never moved")
    cap = {n: c for n, (_, c) in enumerate(got, 1) if c}
    print("captures:", ", ".join("%d%s%s takes %s" % ((n + 1) // 2, "." if n % 2 else "...", got[n - 1][0], c) for n, c in cap.items()))
    assert (cap[19], cap[20], cap[21]) == ("p", "N", "p")                    # 'a knight for two pawns'
    assert (cap[25], cap[26]) == ("n", "R")                                  # 'a rook for a knight'
    assert 31 not in cap and cap[32] == "Q" and 33 not in cap                # 'she never walked out': b8, taken there
    assert not [m for m in at[30].legal_moves if m == chess.Move(chess.B3, chess.B8) and at[30].is_capture(m)]
    out = lambda q, c: [chess.square_name(s) for s, p in q.piece_map().items() if p.color == c and p.piece_type not in (chess.PAWN, chess.KING) and chess.square_rank(s) != (0 if c else 7)]
    print("'he brought out piece after piece': after 9.Bg5 off the back rank White", out(at[17], True), "Black", out(at[17], False))
    assert len(out(at[17], True)) == 4 and len(out(at[17], False)) == 2
    never = [s for s in chess.SQUARES if at[1].piece_at(s) and not at[1].color_at(s) and at[1].piece_type_at(s) != chess.PAWN
             and all(m.from_square != s and m.to_square != s for m in g.mainline_moves())]
    print("black pieces that never moved in the whole game:", [chess.square_name(s) + "=" + at[1].piece_at(s).symbol() for s in never])
    assert never == [chess.E8, chess.F8, chess.H8]
    left = {chess.square_name(s): p.symbol() for s, p in at[27].piece_map().items() if p.color and p.symbol() not in "PK"}
    print("'every piece he had left was in the game', after 14.Rd1:", left)
    assert left == dict(b3="Q", b5="B", g5="B", d1="R")
    val = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
    v = lambda q, c: sum(val[p.piece_type] for p in q.piece_map().values() if p.color == c)
    print("material at the mate: White %d (%s), Black %d" % (v(bd, True), " ".join(sorted(p.symbol() for p in bd.piece_map().values() if p.color and p.symbol() != "P")), v(bd, False)))
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure(dict(Threads=1, Hash=128))
    for n, name in ((18, "before 10.Nxb5"), (19, "after 10.Nxb5"), (23, "after 12.O-O-O"), (24, "before 13.Rxd7"), (25, "after 13.Rxd7"), (30, "before 16.Qb8+"), (31, "after 16.Qb8+")):
        r = e.analyse(at[n], chess.engine.Limit(depth=22, time=30))
        s = r["score"].white()
        print("  Stockfish, %-15s depth %d: %s   %s" % (name, r["depth"], s, at[n].variation_san(r["pv"][:6])))
        assert s.score(mate_score=9999) > 150
        assert n != 30 or s.mate() == 2 and r["pv"][0] == chess.Move(chess.B3, chess.B8)
    e.quit()


def beats():
    """the hits are measured in the song itself: around every pulse the moment of the steepest step up in level, in the kick band (35-140 Hz) on the
    even pulses, in the clap / piano bands (180-2500 Hz, 4-16 kHz) on the odd ones; the grid only says where to look (+-70 ms)"""
    import librosa
    from scipy.signal import butter, sosfiltfilt
    sr, t0 = 48000, P.SONG_IN - 2
    y = librosa.load(str(P.SONG), sr=sr, offset=t0, duration=P.DUR + 4)[0]
    step = {}
    for name, a, z in (("kick", 35, 140), ("mid", 180, 2500), ("air", 4000, 16000)):
        v = sosfiltfilt(butter(4, [a, z], "band", output="sos", fs=sr), y)
        l = 10 * np.log10(np.add.reduceat(v ** 2, np.arange(0, len(v), 48)) / 48 + 1e-6)[:int((P.DUR + 3.9) * 1000)]      # dB per ms
        c = np.concatenate([[0], np.cumsum(l)])
        d = np.zeros(len(l))
        k = np.arange(50, len(l) - 30)
        d[k] = (c[k + 20] - c[k]) / 20 - (c[k] - c[k - 40]) / 40            # 20 ms after against 40 ms before
        step[name] = d * (l > np.percentile(l, 40) - 6)

    def hit(b):
        i = int(round((P.t_of(b) + 2) * 1000))
        return max((step[n][i - 70 + j], (i - 70 + j) / 1000 - 2) for n in (("kick",) if b % 2 == 0 else ("mid", "air")) for j in range(141))
    whole, half = [hit(b)[0] for b in range(P.B0 + 1, P.NOTE + 1)], [max(step[n][int((P.t_of(b + .5) + 2) * 1000) + j] for n in step for j in range(-30, 31)) for b in range(P.B0, P.NOTE)]
    print("step in level on the pulses: median %.0f dB; half way between them (best of all bands) %.0f dB" % (np.median(whole), np.median(half)))
    rows = [("%d%s%s" % ((m["ply"] + 1) // 2, "." if m["ply"] % 2 else "...", m["san"]), P.LAND[m["ply"]]) for m in P.game()[0]]
    rows = [r for r in rows if r[0] != "17.Rd8#"] + [("queen reaches b%d" % (3 + k), P.W0 + k) for k in range(1, P.STEPS)] + [("her walk begins", P.W0), ("THE DROP, insert on", 0)]
    rows += [("rook on d%d%s" % (2 + k, " = 17.Rd8#" * (k == P.STEPS_R - 1)), P.STEP1 + k) for k in range(P.STEPS_R)] + [("the rook sits", P.SIT), ("back to the board", P.BACK)]
    rows += [("branch: " + q, b) for q, b in zip(("knight", "rook", "queen"), P.TREE)] + [("one road to mate", P.LAST), ("CamefromXegave", P.NAME_AT), ("last note", P.NOTE)]
    bad = []
    print("  %-18s %5s %-5s %9s %9s %8s %9s %6s" % ("landing", "pulse", "", "film s", "beat s", "error ms", "frame ms", "step"))
    for name, b in sorted(rows, key=lambda r: r[1]):
        t = P.t_of(b)
        up, h = hit(b)
        fr = np.ceil(t * P.FPS - .5) / P.FPS            # start of the first frame that shows the piece on its square
        e, ef = (t - h) * 1000, (fr - h) * 1000
        print("  %-18s %5d %-5s %9.3f %9.3f %+8.0f %+9.0f %+4.0f dB" % (name, b, "clap" if b % 2 else "KICK", t, h, e, ef, up))
        if b != int(b) or abs(e) > 33.4 or abs(ef) > 33.4:
            bad.append(name)
    gaps = np.diff(sorted(P.LAND.values()))
    assert not bad, bad
    assert all(g == int(g) and g >= 1 for g in gaps)
    cap = [c for c in list(P.CAPS)]
    assert all(abs(c[0] - round(c[0])) < .06 and abs(c[1] - round(c[1])) < .06 for c in cap) and all(c == int(c) for c in P.cuts())
    print("  -> every landing within one frame of a measured hit, on a whole pulse; cuts and captions on whole pulses")


def rays():
    """every strand of the walk is a real line: what the queen, the rook and the bishop attack with her on that square"""
    b = chess.pgn.read_game(open(P.PGN)).end().parent.parent.parent.board()      # before 16.Qb8+
    for n, (q, _) in enumerate(P.RAYS + P.LINES):
        sq = [chess.parse_square(s) for s in q.split()]
        x = b.copy()
        if n < len(P.RAYS):
            x.remove_piece_at(chess.B3)
            x.set_piece_at(sq[0], chess.Piece(chess.QUEEN, True))
        assert x.piece_at(sq[0]).color and all(s in x.attacks(sq[0]) for s in sq[1:]), q
    assert all(b.piece_at(s) is None for s in (chess.B4, chess.B5, chess.B6, chess.B7, chess.B8))
    f = chess.pgn.read_game(open(P.PGN)).end().board()
    assert chess.D8 in f.attacks(chess.G5) and chess.BB_SQUARES[chess.D8] & f.occupied_co[True]
    print("strands: %d lines, each attacked in the real position; b4-b8 empty for the walk; the bishop on g5 guards the rook on d8" % (n + 1))


def captions():
    from draw import width
    cards = [(P.HOOK, P.B0, P.CAPS[0][0])] + [(c[2], c[0], c[1]) for c in P.CAPS] + [
        (P.LEFT[:1], P.HUSH[0], -2.1), (P.LEFT[1:], P.W0, -2.1), (P.AWAY[:1], -2, 0), (P.AWAY[1:], -1, 0), (P.ROAD[:1], 0, P.SIT), (P.ROAD[1:], 1, P.SIT),
        (P.MATED, P.SIT, P.TREE[0]), (P.MATED2, P.BACK, P.TREE[0])] + [([q], b, P.LAST) for q, b in zip(P.GIFTS, P.TREE)] + [(P.END, P.LAST, P.B1), ([P.SIGN], P.NAME_AT, P.B1)]
    for q, a, z in cards:
        for s, x, y, size, _ in q:
            assert x >= 40 and x + width(s, size) <= 1045, s
        print("  %-52s %5.2f - %5.2f s" % (" / ".join(v[0] for v in q), max(0, P.t_of(a)) if a > P.B0 else 0, min(P.DUR, P.t_of(z))))


def files():
    import cv2
    import librosa
    import pyloudnorm as pyln
    from engine2 import audio as A
    for n, f in F.items():
        q = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)
        print("%s: %.1f MB, decode errors %d |" % (n, f.stat().st_size / 1e6, len(q.stderr.splitlines())),
              " | ".join(" ".join(str(s.get(k, "")) for k in ("codec_name", "pix_fmt", "width", "height", "r_frame_rate", "nb_frames", "sample_rate", "duration")) for s in p["streams"]))
        assert not q.stderr and f.stat().st_size < 60e6 and int(p["streams"][0]["nb_frames"]) == P.NF
    pcm = lambda f: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
    mix = pcm(F["song"])
    src = librosa.load(str(P.SONG), sr=48000, mono=False)[0].T.astype(np.float64)
    got = []
    for t0 in (0, 4, 8, 12, 16, 20, 24, 28, 32, 36):
        a = mix[int(t0 * 48000):int((t0 + 1.8) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        o = max(range(-300, 301), key=lambda o: float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))))
        s = src[c0 + o:c0 + o + len(a)].mean(1)
        k = np.dot(a, s) / np.dot(s, s)
        got.append((o / 48, 20 * np.log10(k)))
        print("  song at %4.1f s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, *got[-1], 20 * np.log10(np.std(a - k * s) / np.std(a))))
    got = np.array(got)
    assert np.ptp(got[:, 0]) < .1 and np.ptp(got[:, 1]) < .4
    print("  -> one uncut stretch, one gain")
    print("  loudness per second (dB rms):", " ".join("%.0f" % (10 * np.log10(np.mean(mix[i * 48000:(i + 1) * 48000] ** 2))) for i in range(int(P.DUR))))
    rms = lambda a, b: 10 * np.log10(np.mean(mix[int(a * 48000):int(b * 48000)] ** 2))
    print("  the end: dB rms per 0.25 s over the last 3 s:", " ".join("%.0f" % rms(P.DUR - 3 + k / 4, P.DUR - 2.75 + k / 4) for k in range(12)))
    d = P.t_of(0)
    print("  the drop at %.2f s of the film = %.3f s of the song: 2 s before %.1f dB, 2 s after %.1f dB, whole lead-in %.1f dB, whole rest %.1f dB" % (d, P.HIT, rms(d - 2, d), rms(d, d + 2), rms(0, d), rms(d, P.DUR)))
    tp = A._true_peak_db(mix)
    print("  song version %.2f LUFS, true peak %.2f dBTP | sfx version true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(mix), tp, A._true_peak_db(pcm(F["sfx"]))))
    assert tp <= -1
    w, h = 270, 480
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(F["song"]), "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    m = np.array([np.abs(v[i].astype(np.float32) - v[i + 1]).mean() for i in range(len(v) - 1)])
    print("frames %d, change per frame: median %.2f, still frames (< 0.3): %d" % (len(v), np.median(m), (m < .3).sum()))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))
    cells = [v[min(P.NF - 1, int(P.f_of(q["land"]) + 2))] for q in P.game()[0]] + [v[-1], v[0], v[1]]
    cv2.imwrite(str(P.BUILD / "stills/check_moves.jpg"), np.vstack([np.hstack(cells[k:k + 9]) for k in range(0, len(cells) // 9 * 9, 9)]))


if __name__ == "__main__":
    moves()
    beats()
    rays()
    captions()
    if "final" in sys.argv:
        files()
