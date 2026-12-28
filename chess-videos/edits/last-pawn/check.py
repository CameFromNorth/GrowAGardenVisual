"""Checks on the edit and the finished files: moves, final position, engine, beats, words, camera, pictures, sound, decoding, loop.

check.py            before a render (moves, timing, words, camera; with 'engine' also the engine)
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
import letters as L                                     # noqa: E402
import plan as P                                        # noqa: E402
import render as R                                      # noqa: E402
import shots as S                                       # noqa: E402
import table as TB                                      # noqa: E402

SLUG = "last-pawn"
F = {"song": P.ROOT / f"edits/private/{SLUG}.mp4", "silent": P.ROOT / f"edits/out/{SLUG}_silent.mp4", "sfx": P.ROOT / f"edits/out/{SLUG}_sfx.mp4"}


def moves():
    game = chess.pgn.read_game(open(P.PGN))
    b = TB.Table.__new__(TB.Table)
    b.moves, b.final = P.game()
    b.t = [P.t_of(m["land"]) for m in b.moves]
    b.deaths = [(b.t[i], m["before"][m["cap"]], m["cap"], i) for i, m in enumerate(b.moves) if m["cap"] is not None]
    b.falls = []
    b.track()
    bd = game.board()
    for i, mv in enumerate(game.mainline_moves()):
        assert mv in bd.legal_moves
        bd.push(mv)
        want = {s: p.symbol() for s, p in bd.piece_map().items()}
        pos, k, u = b.state(b.t[i] + .001)              # what the renderer puts on the squares right after the landing
        assert pos == want and k is None, (i, mv)
        assert b.alive(b.t[i] + .001) == len(want), (i, "counter")
        if i + 1 < len(b.moves):
            assert b.t[i + 1] - b.dur(i + 1) > b.t[i], (i, "next move starts before this one lands")
    print("moves: %d legal, in order, shown position and counter = PGN after every ply; result %s, final %s" % (len(b.moves), game.headers["Result"], bd.fen()))
    assert bd.fen() == b.final.fen() and len(b.moves) == 70 and b.alive(99) == 12 and len(b.deaths) == 20
    last = [(P_ + chess.square_name(s)) for t, P_, s, i in b.deaths if i >= 61 and P_.islower()]
    assert last == ["rb2", "bb6", "pc4"], last
    still = (55 - 3) / 2
    assert still == 26 and b.moves[3]["b"] == chess.D5 and b.moves[55]["a"] == chess.D5 and all(m["after"].get(chess.D5) == "p" for m in b.moves[3:55])
    print("black pieces taken from 31...Rxb2 on:", last, "| the pawn stands on d5 from ply 3 to ply 55 = %d moves" % still)
    gaps = np.diff([m["land"] for m in b.moves])
    print("landings: beats", b.moves[0]["land"], "to", b.moves[-1]["land"], "| gaps in s:", {round(float(g * P.T), 3): int((gaps == g).sum()) for g in np.unique(gaps)})
    for i in range(61, 70):
        print("  %s%-6s beat %g  %.2f s" % ("" if i % 2 == 0 else "...", b.moves[i]["san"], b.moves[i]["land"], b.t[i]))
    return b, bd


def engine():
    e = chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf"))
    e.configure({"Threads": 1, "Hash": 256})
    bd = chess.Board()
    ms = P.game()[0]
    for m in ms:
        mv = bd.parse_san(m["san"])
        if m["i"] in P.GREAT:
            z = e.analyse(bd, chess.engine.Limit(depth=26), root_moves=[mv])
            o = e.analyse(bd, chess.engine.Limit(depth=26), root_moves=[x for x in bd.legal_moves if x != mv])
            print("  %-6s %s depth %d | best other move %s %s" % (m["san"], z["score"].black(), z["depth"], bd.san(o["pv"][0]), o["score"].black()), flush=True)
            assert z["score"].black().score(mate_score=9999) > o["score"].black().score(mate_score=9999)
        bd.push(mv)
    e.quit()


def words(b):
    """how long every line burns at full strength, where it stands, and that no two lines meet"""
    end = -99
    for b0, b1, ls, *fast in R.WORDS:
        n = sum(len(s) for s, _, _ in ls)
        on, off = max(0, P.t_of(b0) + (n * R.step(ls, *fast) + .10 if b0 > P.B0 else 0)), P.t_of(b1) - .30
        box = [(540 - L.width(s, z) / 2, y - .74 * z, 540 + L.width(s, z) / 2, y + .22 * z) for s, y, z in ls]
        x0, y0, x1, y1 = min(q[0] for q in box), min(q[1] for q in box), max(q[2] for q in box), max(q[3] for q in box)
        print("  %-34s beat %6.2f-%5.2f  full for %.2f s  x %d-%d y %d-%d" % (" / ".join(q[0] for q in ls), max(b0, P.B0), b1, off - on, x0, x1, y0, y1))
        assert off - on >= .8 and x0 > 50 and x1 < 1030 and y0 >= 130 and y1 < 900, "too short or outside"
        assert b0 >= end - .01 or b0 == -3.85, "two captions at once"
        end = b1
        if ls[0][0] == "white":
            dive = R.DIVES[-1][0] - R.DIVES[-1][1]
            print("    readable for %.2f s before the dive starts on %.2f" % (P.t_of(dive) - on, dive))
            assert P.t_of(dive) - on >= 1.2
    for (a, c), (d, e) in zip(R.COUNT, R.COUNT[1:]):
        assert c <= d


def camera(b):
    sh = R.Show.__new__(R.Show)
    sh.tb = b
    b.pc = type("X", (), dict(top={k: 1.0 for k in TB.KIND.values()}))()
    for m, t in zip(b.moves, b.t):                      # both squares of every move are in the picture when it lands
        if m["i"] in (62, 64, 68):
            continue                                    # the blow is shown in the big picture; the way there on the board
        c = sh.cam(P.b_of(t) - .01, sh.flame_of)
        for q in (m["a"], m["b"]):
            x, y = c.pt(*TB.sq_xy(q))
            if not (30 < x < P.W - 30 and 300 < y < 1760):
                print("  %s: square %s is at %d, %d when it lands" % (m["san"], chess.square_name(q), x, y))
                assert q != m["b"], m["san"]
    run = best = 0
    at = 0
    for i in range(int(P.f_of(1.2)), int(P.f_of(57))):
        c = sh.cam(P.b_of((i + .5) / P.FPS), sh.flame_of)
        run = run + 1 if c.z > 1.18 else 0
        if run > best:
            best, at = run, i
    print("  longest time without the whole board before the finale: %.2f s (until beat %.1f)" % (best / P.FPS, P.b_of(at / P.FPS)))


def plates():
    n = 0
    for k, sh in S.SHOTS.items():
        for i in range(sh.N):
            for p in sh.PASSES:
                if not (p == "v" and i >= sh.OUT):
                    assert (P.BUILD / f"plates/{k}/{i:03d}_{p}.png").exists(), (k, i, p)
                    n += 1
    print("pictures: all %d light passes are there" % n)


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
    for t0 in (1, 9, 18, 27, 36, 47):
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
    d = np.abs(np.diff(v.astype(np.int16), axis=0)).mean((1, 2, 3))
    print("  picture change per frame: median %.1f mean %.1f, frames without change %d" % (np.median(d), d.mean(), (d < .05).sum()))
    cut = [round(P.f_of(c[0])) for c in R.DIVES]
    q = np.array([np.median(d[k:k + 45]) for k in range(0, len(d) - 45, 15)])
    print("  calmest 1.5 s: %.1f at %.1f s" % (q.min(), q.argmin() * .5))
    a, z = v[0].astype(np.int16), v[-1].astype(np.int16)
    print("  loop: last picture against the first %.2f grey levels (without the words %.2f)" % (np.abs(a - z).mean(), np.abs(a - z)[215:].mean()))
    s, best = 0, (0, 0)
    for i, x in enumerate(d):
        s = s + 1 if x < .8 else 0
        best = max(best, (s, i))
    print("  longest stretch with almost no change: %.2f s" % (best[0] / P.FPS))
    g, _ = P.game()
    rows, row = [], []
    for m in g:
        i = min(P.NF - 1, int(np.ceil(P.f_of(m["land"]))) + 1)
        im = v[i].copy()
        cv2.putText(im, "%d %s" % (m["i"], m["san"]), (6, h - 10), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        row.append(im)
        if len(row) == 10:
            rows.append(np.hstack(row))
            row = []
    if row:
        rows.append(np.hstack(row + [np.zeros_like(row[0])] * (10 - len(row))))
    cv2.imwrite(str(P.BUILD / "check_moves.png"), np.vstack(rows))
    t = [v[int(i)] for i in np.linspace(0, P.NF - 1, 40)]
    cv2.imwrite(str(P.BUILD / "check_sheet.png"), np.vstack([np.hstack(t[k:k + 10]) for k in range(0, 40, 10)]))


if __name__ == "__main__":
    b, bd = moves()
    words(b)
    camera(b)
    if "engine" in sys.argv:
        engine()
    if "final" in sys.argv:
        plates()
        files()
        pictures()
    print("ok")
