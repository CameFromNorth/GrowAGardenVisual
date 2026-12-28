"""Checks on the edit and the finished files: moves, final position, the line after the game, beats, captions, sound, decoding, loop.

check.py            before a render (moves, engine, timing, captions)
check.py final      the files in edits/private and edits/out as well, plus a sheet with one frame after every move"""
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

SLUG = P.SLUG
F = {"song": P.ROOT / f"edits/private/{SLUG}.mp4", "silent": P.ROOT / f"edits/out/{SLUG}_silent.mp4", "sfx": P.ROOT / f"edits/out/{SLUG}_sfx.mp4"}


def moves():
    game = chess.pgn.read_game(open(P.PGN))
    b = BD.Board.__new__(BD.Board)
    b.moves, b.final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    bd = game.board()
    for n, mv in enumerate(game.mainline_moves()):
        assert mv in bd.legal_moves
        i = n - P.SKIP
        if i == 0:
            assert b.moves[0]["before"] == {s: p.symbol() for s, p in bd.piece_map().items()}
        bd.push(mv)
        if i < 0:
            continue
        want = {s: p.symbol() for s, p in bd.piece_map().items()}
        pos, k, u = b.state(b.t[i] + .001)              # what the renderer puts on the squares right after the landing
        assert pos == want and k is None, (i, mv)
        if i + 1 < len(b.moves):
            assert b.t[i + 1] - b.dur(i + 1) > b.t[i], (i, "next move starts before this one lands")
    print("moves: %d plies legal, %d shown (from 15.O-O, none left out), shown position = PGN after every ply; result %s, final %s" % (n + 1, len(b.moves), game.headers["Result"], bd.fen()))
    assert bd.fen() == b.final.fen() and n + 1 == 50 and len(b.moves) == 22
    return b, bd


def beats(b):
    """every landing against the onsets measured in the song"""
    import beats as BT
    A, o, _ = BT.onsets()
    print("landings (frame = first frame that shows the piece on its square):")
    prev, bad = None, 0
    line = np.polyfit(np.arange(len(P.BEATS)), P.BEATS, 1)
    for what, k in [("the queen falls (picture)", P.FALL)] + [(P.label(m), m["land"]) for m in b.moves] + [("26.Qxe4 (not played)", P.GHOST[0]), ("26...Rxh2# (not played)", P.GHOST[1])]:
        t = P.t_of(k)
        f = next(i for i in range(P.NF) if P.b_of((i + .5) / P.FPS) >= k)
        song = P.SONG_IN + f / P.FPS               # when this frame comes on
        q, st = BT.nearest(A, o, P.SONG_IN + t, .035)
        cy = BT.nearest(A, BT.onsets.cymbal, P.SONG_IN + t, .035)[1]
        grid = float(np.polyval(line, k))             # the steady beat: a landing may not sit between two of them
        e = 1000 * (song - q)
        gap = "" if prev is None or t < prev else "%.2f s" % (t - prev)
        ok = abs(e) <= 33.4 and k == int(k) and abs(q - grid) <= .035 and max(st, cy) >= 3.5
        bad += not ok
        print("  %-27s beat %2d  film %6.3f s  frame %4d  stroke %.3f s  error %+3.0f ms  strength %4.1f  cymbal %4.1f  %s%s" % (what, k, t, f, q, e, st, cy, gap, "" if ok else "  <-- CHECK"))
        prev = t
    all_ = sorted(((BT.nearest(A, o, P.SONG_IN + P.t_of(k), .05)[1], k) for k in range(int(P.B1))), reverse=True)
    at = {k: q for q, k in all_}
    print("  strongest beats of the stretch (strength, beat):", [(round(float(q), 1), k) for q, k in all_[:8]])
    land = sorted(((at[m["land"]], P.label(m)) for m in b.moves), reverse=True)
    print("  strongest landings:", [(round(float(q), 1), k) for q, k in land[:6]])
    assert land[0][1] == "24.Qxd2" and at[P.QXD] == max(at[k] for k in range(P.LAND[0], P.GHOST[1] + 1))       # the rook falls on the hardest stroke between the first move and the mate
    print("  beats between two landings:", sorted(set(np.diff(P.LAND).tolist())))
    assert set(np.diff(P.LAND).tolist()) <= {1, 2}
    d = np.diff([P.t_of(m["land"]) for m in b.moves])
    print("  shortest time between two moves %.3f s; flagged: %d" % (d.min(), bad))
    assert d.min() >= .5 and not bad
    import librosa                                      # the cut does not touch a sung word at either end
    v, sr = librosa.load(str(P.BUILD / "voice.flac"), sr=None)
    db = lambda t, d: float(20 * np.log10(np.sqrt((v[int(t * sr):int((t + d) * sr)] ** 2).mean()) + 1e-9))
    end = P.SONG_IN + P.DUR
    lead, first, last = db(P.SONG_IN, .06), db(P.SONG_IN + .15, .15), db(end - .10, .10)
    print("  song %.3f-%.3f s | singer alone: first 60 ms %.0f dB (the end of the note before), title word %.0f dB, last 100 ms %.0f dB" % (P.SONG_IN, end, lead, first, last))
    assert lead < first - 6 and last < first - 12


def wiki(moves_):
    """the same game as printed in https://en.wikipedia.org/wiki/Rotlewi_versus_Rubinstein , taken from the page's source on 27 Dec 2026"""
    t = """1.d4 d5 2.Nf3 e6 3.e3 c5 4.c4 Nc6 5.Nc3 Nf6 6.dxc5 Bxc5 7.a3 a6 8.b4 Bd6 9.Bb2 O-O 10.Qd2 Qe7 11.Bd3 dxc4 12.Bxc4 b5 13.Bd3 Rd8 14.Qe2 Bb7 15.O-O Ne5 16.Nxe5 Bxe5 17.f4 Bc7 18.e4 Rac8
    19.e5 Bb6+ 20.Kh1 Ng4 21.Be4 Qh4 22.g3 Rxc3 23.gxh4 Rd2 24.Qxd2 Bxe4+ 25.Qg2 Rh3"""
    import re
    w = re.sub(r"\d+\.", " ", t).split()
    print("lichess study = Wikipedia text, ply for ply:", w == moves_, len(w))
    assert w == moves_


def longest(b, n=3):
    """how many moves Black needs to mate, White to move, whatever White plays (None: more than n)"""
    def black(b, n):
        for m in list(b.legal_moves):
            b.push(m)
            try:
                if b.is_checkmate() or (n > 1 and not b.is_stalemate() and all(reply(b, r, n - 1) for r in list(b.legal_moves))):
                    return True
            finally:
                b.pop()
        return False

    def reply(b, r, n):
        b.push(r)
        try:
            return black(b, n)
        finally:
            b.pop()
    return {b.san(m): next((k for k in range(1, n + 1) if reply(b, m, k)), None) for m in list(b.legal_moves)}


def engine(bd):
    g = chess.pgn.read_game(open(P.PGN))
    b, sans, ledger, ev = g.board(), [], [], {}
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure({"Threads": 1, "Hash": 128})
    for n, m in enumerate(g.mainline_moves()):
        name = P.label(dict(ply=n, san=b.san(m)))
        sans.append(b.san(m))
        if n >= P.SKIP and b.is_capture(m):
            ledger.append((name, "white" if n % 2 == 0 else "black", chess.piece_name(b.piece_type_at(m.to_square))))
        if name == "22...Rxc3":                         # the queen is attacked and could go away; he takes the knight instead
            assert b.is_attacked_by(chess.WHITE, chess.H4)
            away = [b.san(q) for q in b.legal_moves if q.from_square == chess.H4]
            print("22...Rxc3: the queen on h4 is attacked by the pawn g3 and had %d moves; he left her" % len(away), away)
        if name == "23...Rd2":
            assert not b.is_capture(m) and not b.gives_check(m)
        if name == "20...Ng4":
            z = chess.Board(b.fen())
            z.remove_piece_at(chess.G2)
            assert chess.H1 in z.attacks(chess.B7) and b.king(chess.WHITE) == chess.H1 and chess.G1 in b.attacks(chess.B6)
            print("20.Kh1: the bishop b7 looks down the diagonal to g2 and the king on h1, the bishop b6 covers g1 beside him")
        b.push(m)
        if name in ("21...Qh4", "22.g3", "22...Rxc3", "23.gxh4", "23...Rd2", "24.Qxd2", "25...Rh3"):
            ev[name] = e.analyse(b, chess.engine.Limit(depth=18))["score"].white()
    e.quit()
    wiki(sans)
    print("captures from 15.O-O on:", "; ".join("%s: %s takes a %s" % q for q in ledger))
    i = [q[0] for q in ledger].index("22...Rxc3")
    assert ledger[i:] == [("22...Rxc3", "black", "knight"), ("23.gxh4", "white", "queen"), ("24.Qxd2", "white", "rook"), ("24...Bxe4+", "black", "bishop")]
    print("  bill: he gave a queen and a rook (14 points), he took a knight and a bishop (6 points)")
    print("  eval for White:", {k: str(v) for k, v in ev.items()})
    assert not bd.is_game_over() and not bd.is_check() and g.headers["Result"] == "0-1" and bd.turn == chess.WHITE        # so White resigned
    l = longest(bd)
    print("White to move in the final position; Black mates in so many moves after:", l)
    assert all(l.values()) and l["Qxe4"] == 1
    x = bd.copy()
    for q in ("Qxe4", "Rxh2"):
        x.push_san(q)
    assert x.is_checkmate()
    print("26.Qxe4 Rxh2 (shown, not played) is mate:", x.fen())
    print("  checked by:", [x.piece_at(q).symbol() + chess.square_name(q) for q in x.checkers()])
    n = x.copy()
    n.remove_piece_at(chess.H1)
    shown = {q for q, _ in b_.closed()}
    for q in chess.SquareSet(chess.BB_KING_ATTACKS[chess.H1]):
        t = n.copy()
        own = t.piece_at(q)
        t.remove_piece_at(q)
        a = [t.piece_at(v).symbol() + chess.square_name(v) for v in t.attackers(chess.BLACK, q)]
        print("  %s %s closed, covered by %s" % (chess.square_name(q), "(black %s stands there)" % chess.piece_name(own.piece_type) if own else "(empty)", ", ".join(a)))
        assert a and q in shown and (own is None or own.color == chess.BLACK)
    print("  no white piece can take the rook on h2 or step between:", not any(True for _ in x.legal_moves))
    assert P.GHOST[1] - P.GHOST[0] == 2


def captions():
    """every line: how long it stands perfectly still, its margins, the space between its letters; both squares of every move in the picture"""
    from draw import GAP, font, line, more, width
    still = {}
    for i in range(P.NF):
        b = P.b_of((i + .5) / P.FPS)
        moving = any(cut - before * .55 < b < cut + after * .45 for cut, before, after in R.DIVES)
        for scene, r in (("hook", P.HOOK), ("shy", P.SHY), ("board", (P.SHY[1], P.DARK[0])), ("dark", P.DARK), ("last", P.LAST)):
            if r[0] <= b < r[1]:
                for s, x, y, size, col, vx, e in R.words(scene, b):
                    tr = -.03 if scene == "last" and size < 60 else -.058
                    x1 = x + width(s, size, 700 if tr == -.03 else 800, tr)
                    covered = any(q[0] <= b < q[3] and q[6][-3:] != "top" for q in R.EVENTS) and scene == "board"
                    if abs(vx) < 2 and abs(x - round(x / 1) * 1) < 2 and e > .9 and not moving and not covered and x >= 60 and x1 <= P.W - 60 and y - .75 * size > 60:
                        still[s] = still.get(s, 0) + 1
    bad = 0
    for sc, b0, b1, _, lines in R.SCRIPT:
        need = 2.0 if len(lines) > 2 else 1.5
        t = min(still.get(q[0], 0) for q in lines) / P.FPS          # all lines together: the last one to arrive counts
        ok = t >= need
        bad += not ok
        print("  %-52s %5.2f-%5.2f s  still %.2f s%s" % (" / ".join(q[0] for q in lines), max(0, P.t_of(max(0, b0))), P.t_of(b1), t, "" if ok else "  <-- TOO SHORT"))
        for q in lines:
            for a, c in zip(q[0], q[0][1:]):
                assert a == " " or c == " " or more(a + c, 800, -.058) >= 0
    assert not bad
    end = [q for q in R.SCRIPT if q[0] == "last"][0]
    n = sum(len(q[0].split()) for q in end[4])
    print("  closing text: %d words; from the mate to the end %.2f s" % (n, P.DUR - P.t_of(P.GHOST[1])))
    assert n <= 10 and P.DUR - P.t_of(P.GHOST[1]) <= 5
    board = [q for q in R.SCRIPT if q[0] == "board"]
    for q in board[:-1]:                                # (the last one is "white resigned.")
        n = sum(q[1] <= m["land"] < q[2] for m in P.game()[0])
        assert n >= 2, "more than one caption per two moves"
    sh = R.Show.__new__(R.Show)
    sh.b = BD.Board.__new__(BD.Board)
    sh.b.moves, _ = P.game()
    sh.b.t = [P.t_of(m["land"]) for m in sh.b.moves]
    for m, t in zip(sh.b.moves, sh.b.t):                # both squares, whole, while the piece travels and when it lands
        for q in (t, t - .10):
            c = sh.cam(P.b_of(q))
            for k in (m["a"], m["b"]):
                x, y = BD.X0 + BD.cell(k)[0] * BD.SQ, BD.Y0 + BD.cell(k)[1] * BD.SQ
                z = [c.pt(x + u, y + v) for u in (0, BD.SQ) for v in (0, BD.SQ)]
                assert all(-6 < X < P.W + 6 and 0 < Y < P.H for X, Y in z), (m["san"], chess.square_name(k), z)
    run = best = 0
    for i in range(int(P.f_of(P.SHY[1])), int(P.f_of(P.KEY))):
        run = run + 1 if sh.cam(P.b_of((i + .5) / P.FPS)).z > 1.13 else 0
        best = max(best, run)
    print("  both squares of all %d moves are inside the picture; longest time without the whole board %.2f s" % (len(sh.b.t), best / P.FPS))
    assert best / P.FPS <= 1.8
    # the final position and the mate: whole board, camera and pieces dead still, from when to when
    for what, b0, b1 in (("final position", P.KEY, P.C1), ("mate", P.GHOST[1], P.C2)):
        run = best = 0
        prev = None
        for i in range(int(P.f_of(b0)), int(P.f_of(b1)) + 1):
            q = P.b_of((i + .5) / P.FPS)
            if not b0 <= q < b1:
                continue
            cut = next(d for d in R.DIVES if d[0] == b1)
            c = sh.cam(q)
            box = np.array([c.pt(BD.X0 + u, BD.Y0 + v) for u in (0, 976) for v in (0, 976)])
            z = float(np.exp(2.55 * max(0, (q - b1 + cut[1]) / cut[1]) ** 2.6))
            ok = prev is not None and np.abs(box - prev).max() < .35 and z < 1.004 and (what != "mate" or q > P.GHOST[1] + .04 + .07 * 2 + .05) and box[:, 0].min() > 0 and box[:, 0].max() < P.W
            prev = box
            run = run + 1 if ok else 0
            best = max(best, run)
        print("  %s: whole board, nothing moves for %.2f s" % (what, best / P.FPS))
        assert best / P.FPS >= 2.0 - 1e-9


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
    for t0 in (0.5, 7, 14, 21, 28, 35):
        a = mix[int(t0 * 48000):int((t0 + 2) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0) * 48000)
        best = max((float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))), o) for o in range(-400, 401))
        s = src[c0 + best[1]:c0 + best[1] + len(a)].mean(1)
        g = np.dot(a, s) / np.dot(s, s)
        print("  song at %4.1f s: offset %+.2f ms, gain %.2f dB, rest %.0f dB" % (t0, best[1] / 48, 20 * np.log10(g), 20 * np.log10(np.std(a - g * s) / np.std(a))))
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
    game, _ = P.game()
    cells = []
    for q in game:
        c = v[min(P.NF - 1, int(np.ceil(P.f_of(q["land"]) - .5)) + 1)].copy()
        cv2.putText(c, P.label(q), (8, 470), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 220), 2, cv2.LINE_AA)
        cells.append(c)
    while len(cells) % 12:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(P.BUILD / "stills/check_moves.png"), np.vstack([np.hstack(cells[k:k + 12]) for k in range(0, len(cells), 12)]))
    pick = np.linspace(0, P.NF - 1, 40).astype(int)
    cv2.imwrite(str(P.BUILD / "stills/check_sheet.png"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    b_, bd = moves()
    beats(b_)
    engine(bd)
    captions()
    if "final" in sys.argv:
        files()
        pictures()
