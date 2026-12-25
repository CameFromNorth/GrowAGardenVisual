"""check.py: moves against the PGN, every chess claim in the words, evaluations, timing; with "final" also the finished files (decode, song, peaks, sheets)."""
import json
import subprocess
import sys

import chess
import chess.engine
import chess.pgn
import numpy as np

import plan as P

VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9}


def chess_part():
    g = chess.pgn.read_game(open(P.PGN))
    assert not g.errors
    b = g.board()
    for m in g.mainline_moves():
        assert m in b.legal_moves
        b.push(m)
    secs = P.sections()                                 # this also asserts that the moves shown = the PGN's
    f = secs[2][3]
    assert f.fen() == b.fen() and g.headers["Result"] == "0-1" and not b.is_game_over()
    print("PGN legal, %d plies, last move %s, result 0-1 without mate = resignation; moves shown = plies %d-%d of the PGN" % (b.ply(), "23...Qg3", P.FIRST_PLY, b.ply()))
    takes = sorted(b.san(m) for m in b.legal_moves if m.to_square == chess.G3)
    assert takes == ["Qxg3", "fxg3", "hxg3"]
    print("captures of the queen on g3:", takes)
    q = b.copy()
    q.pop()
    assert chess.C5 in q.attackers(chess.WHITE, chess.C3) and q.piece_at(chess.C3).symbol() == "q"
    print("after 23.Rc5 the queen on c3 is attacked by", [chess.square_name(s) for s in q.attackers(chess.WHITE, chess.C3)])
    for gh, (_, _, _, sb, ms) in zip(P.GHOSTS, secs[2:5]):
        x = sb.copy()
        for _, m, _ in ms:
            x.push(m)
        mat = {c: "".join(sorted(p.symbol() for p in x.piece_map().values() if p.color == c and p.piece_type != 6)) for c in (True, False)}
        print("  %-18s %-32s -> %s | White %s, Black %s" % (gh["head"], " ".join(s for _, _, s in ms), "MATE" if x.is_checkmate() else "no mate", mat[True], mat[False]))
        if gh["word"] == "mate.":
            assert x.is_checkmate()
        else:                                           # equal except for one black knight
            assert sorted(mat[False].lower()) == sorted(mat[True].lower() + "n")
    # forced replies in the two mates and the check on h1
    x = f.copy()
    x.push_san("fxg3"), x.push_san("Ne2+")
    assert x.legal_moves.count() == 1
    x = f.copy()
    x.push_san("Qxg3"), x.push_san("Ne2+")
    assert x.legal_moves.count() == 1
    x.push_san("Kh1"), x.push_san("Nxg3+"), x.push_san("fxg3")
    x.push_san("Rxf1#")
    assert x.is_checkmate()
    print("after 25...Nxg3+ the knight is safe: 26.fxg3 Rxf1 is mate; 25.Kh1 is the only move in both lines")
    ev = json.load(open(P.HERE / "evals.json"))
    seen = {s[3].epd() for s in secs}
    for s in secs:
        x = s[3].copy()
        for _, m, san in s[4]:
            x.push(m)
            seen.add(x.epd())
    assert seen == set(ev) and all(v[2] >= 20 or v[:2] == ["mate", 0] for v in ev.values())
    assert all(ev[s[3].epd()][1] < 0 for s in secs[2:5])
    with chess.engine.SimpleEngine.popen_uci(str(P.ROOT / "vendor/sf")) as e:
        i = e.analyse(f, chess.engine.Limit(depth=22), multipv=3)
        print("best tries after 23...Qg3:", [(f.san(v["pv"][0]), str(v["score"].white())) for v in i])
        x = secs[4][3].copy()
        for _, m, _ in secs[4][4]:
            x.push(m)
        assert e.analyse(x, chess.engine.Limit(depth=22))["score"].white().score() < -400
    bts = [bt for s in secs for bt, _, _ in s[4]]
    gaps = [(y - x) * P.BEAT for s in secs for (x, _, _), (y, _, _) in zip(s[4], s[4][1:])]
    print("seconds between moves: min %.2f max %.2f | %d moves" % (min(gaps), max(gaps), len(bts)))
    assert min(gaps) >= .5
    print("words on screen:")
    for a, z, L in P.CAPS:
        print("  %5.2f-%5.2f  %s" % (0 if a == P.B0 else P.t_of(a), min(P.DUR, P.t_of(z)), " / ".join(l[0] for l in L)))
    for gh in P.GHOSTS:
        print("  %5.2f-%5.2f  %s  [not played]  %s at %.2f" % (P.t_of(gh["on"]), P.t_of(gh["off"]), gh["head"], gh["word"], P.t_of(gh["at"])))


def files():
    import cv2
    import librosa
    import pyloudnorm as pyln
    sys.path.append(str(P.ROOT))
    from engine2 import audio as A
    F = {"song": P.ROOT / f"edits/private/{P.SLUG}.mp4", "sfx": P.ROOT / f"edits/out/{P.SLUG}_sfx.mp4", "silent": P.ROOT / f"edits/out/{P.SLUG}_silent.mp4"}
    for k, f in F.items():
        p = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames,sample_rate:format=duration,size", "-of", "compact=nk=1", str(f)], capture_output=True, text=True).stdout.split()
        d = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True).stderr
        print(k, p, "decode errors:", len(d.splitlines()))
        assert not d and f.stat().st_size < 60e6
    pcm = lambda f: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
    mix = pcm(F["song"])
    src, _ = librosa.load(str(P.SONG), sr=48000, mono=False)
    src = src.T.astype(np.float64)
    gs = []
    for t0 in range(0, int(P.DUR)):
        a = mix[int((t0 + .03) * 48000):int((t0 + .53) * 48000)].mean(1)
        c0 = int((P.SONG_IN + t0 + .03) * 48000)
        o = max(range(-200, 201), key=lambda o: float(np.dot(a, src[c0 + o:c0 + o + len(a)].mean(1))))
        s = src[c0 + o:c0 + o + len(a)].mean(1)
        gs.append((o / 48, 20 * np.log10(np.dot(a, s) / np.dot(s, s)), 20 * np.log10(np.std(a - np.dot(a, s) / np.dot(s, s) * s) / np.std(a))))
    gs = np.array(gs)
    print("song at every second: offset %.2f..%.2f ms, gain %.2f..%.2f dB, rest at most %.0f dB" % (gs[:, 0].min(), gs[:, 0].max(), gs[:, 1].min(), gs[:, 1].max(), gs[:, 2].max()))
    assert np.ptp(gs[:, 0]) < .5 and np.ptp(gs[:, 1]) < .5
    kw = [pyln.Meter(48000, block_size=.4).integrated_loudness(mix[i * 48000:(i + 1) * 48000]) for i in range(int(P.DUR))]
    print("LUFS per second:", " ".join("%.1f" % v for v in kw))
    tp = {k: float(A._true_peak_db(pcm(F[k]))) for k in ("song", "sfx")}
    print("integrated %.2f LUFS, true peak" % pyln.Meter(48000).integrated_loudness(mix), {k: round(v, 2) for k, v in tp.items()})
    assert max(tp.values()) <= -1
    w, h = 270, 480
    v = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(F["song"]), "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout, np.uint8).reshape(-1, h, w, 3)
    assert len(v) == P.NF
    m = np.array([np.abs(v[i].astype(np.float32) - v[i + 1]).mean() for i in range(len(v) - 1)])
    print("frames %d | picture change per frame: median %.2f, longest run below 0.25: %d frames | board of last frame against first: %.2f" % (
        len(v), np.median(m), max(len(s) for s in "".join("x" if q < .25 else " " for q in m).split(" ")), np.abs(v[-1][165:].astype(np.float32) - v[0][165:]).mean()))
    pick = np.linspace(0, P.NF - 1, 30).astype(int)
    cv2.imwrite(str(P.BUILD / "sheet.jpg"), np.vstack([np.hstack([v[i] for i in pick[k:k + 10]]) for k in range(0, 30, 10)]))


if __name__ == "__main__":
    chess_part()
    if "final" in sys.argv:
        files()
