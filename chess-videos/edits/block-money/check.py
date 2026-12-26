"""check.py          moves = PGN, losses before the drop, every ply from 20.Ke2 to the mate, landings on the beat, covered squares, flashes
check.py final    also the finished files: size, frame count, decoding, the song in one piece at one gain, true peak"""
import json
import math
import subprocess
import sys

import chess
import chess.pgn
import numpy as np

import film as F
import plan as P

ROOT = P.ROOT


def game():
    g, b = P.game()
    pgn = chess.pgn.read_game(open(P.PGN))
    q, san = pgn.board(), []
    for m in pgn.mainline_moves():
        san.append(q.san(m))
        q.push(m)
    assert [m["san"] for m in g] == san and len(g) == 45 and q.is_checkmate() and pgn.headers["Result"] == "1-0"
    lost = [(m["ply"], m["san"], m["cap"]) for m in g if m["cap"] and m["ply"] % 2 == 0]
    print("Black takes:", lost)
    pieces = [x for x in lost if x[2] != "P"]
    assert [(p, s, c) for p, s, c in pieces] == [(22, "cxb5", "B"), (36, "Bxg1", "R"), (38, "Qxa1+", "R"), (44, "Nxf6", "Q")]
    assert sorted(P.KEEP) == [22, 36, 38, *range(39, 46)] and list(P.KEEP.values()) == sorted(P.KEEP.values())
    for p, l in P.KEEP.items():
        f = math.ceil(P.t_of(l) * P.FPS - 1e-6)
        k = P.shot(P.bt(f))
        now = {n: c for c, n, _ in F.state(P.bt(f), k)[0]}
        if "mover" in now:                               # another piece is already on its way
            continue
        assert now == g[p - 1]["after"], (p, now)
        assert 0 <= f / P.FPS - P.t_of(l) <= 1 / P.FPS + 1e-6
        ff = f - 1
        kk = P.shot(P.bt(ff))
        assert any(n == "mover" for _, n, _ in F.state(P.bt(ff), kk)[0]), (p, "no movement before the landing")
        print(f"  {p:2d} {g[p - 1]['san']:6s} beat {l:4.1f}  {P.t_of(l):6.2f} s  shot {k}")
    gaps = np.diff([P.t_of(l) for p, l in P.KEEP.items() if p >= 39])
    print("seconds between the plies from 20.Ke2 on:", np.round(gaps, 2))
    assert gaps.min() > 1.5
    # the net round the king
    s = chess.parse_square("d8")
    assert b.king(chess.BLACK) == s
    free = [chess.square_name(x) for x in b.attacks(s) if not (b.piece_at(x) and b.piece_at(x).color == chess.BLACK)]
    assert set(free) == set(P.COVERED) and all(b.attackers(chess.WHITE, chess.parse_square(x)) for x in free), free
    print("king on d8: free squares", free, "all covered; own men on", [chess.square_name(x) for x in b.attacks(s) if chess.square_name(x) not in free])
    w = np.array([_white(f) for f in range(P.N)])
    print("flashes:", len(P.FLASH), "| shortest distance %.2f s" % (np.diff(P.FLASH).min() * P.TB), "| frames above .95 in a row:", max(len(x) for x in "".join("1" if v > .95 else "0" for v in w).split("0")))
    print("frames", P.N, "seconds %.2f" % (P.N / P.FPS), "words", [" ".join(q for _, q in x) for x, _ in P.WORDS])


def _white(f):
    import finish
    return finish.white(f)


def ff(*a):
    return subprocess.run(a, capture_output=True, text=True)


def sound(f, n=None):
    x = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(x, np.float32).reshape(-1, 2).T.astype(np.float64)


def final():
    sys.path.insert(0, str(ROOT))
    from engine2 import audio as A
    ref = sound(P.SONG)[:, :int(P.N / P.FPS * 48000)]
    for f, au in ((ROOT / "edits/private/block-money.mp4", "song"), (ROOT / "edits/out/block-money_sfx.mp4", "sfx"), (ROOT / "edits/out/block-money_silent.mp4", None)):
        j = json.loads(ff("ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(f)).stdout)["streams"]
        v = next(s for s in j if s["codec_type"] == "video")
        a = [s for s in j if s["codec_type"] == "audio"]
        err = ff("ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-").stderr
        assert (v["width"], v["height"], v["pix_fmt"], v["r_frame_rate"], v["codec_name"]) == (1080, 1920, "yuv420p", "30/1", "h264"), v
        assert int(v["nb_read_frames"]) == P.N and not err, (v["nb_read_frames"], err)
        assert bool(a) == bool(au)
        s = f"{f.name}: 1080x1920 30 fps h264 yuv420p, {v['nb_read_frames']} frames, no decode errors"
        if au:
            y = sound(f)
            s += ", true peak %.2f dB" % A._true_peak_db(y.T)
            if au == "song":
                n = min(ref.shape[1], y.shape[1])
                r, z = ref[:, :n].mean(0), y[:, :n].mean(0)
                k = np.fft.irfft(np.fft.rfft(z, 2 * n) * np.conj(np.fft.rfft(r, 2 * n)))
                lag = int(np.argmax(k))
                lag = lag - 2 * n if lag > n else lag
                r, z = (r[:n - lag], z[lag:]) if lag >= 0 else (r[-lag:], z[:n + lag])
                fx = sound(P.OUT / "sfx_in_mix.wav").mean(0)
                fx = np.pad(fx, (0, max(0, len(z) + max(0, lag) - len(fx))))[max(0, lag):][:len(z)]
                g, d = [], []
                for i in range(0, len(r) - 48000 - 14400, 48000):
                    p, e = r[i:i + 48000], z[i:i + 48000] - fx[i:i + 48000]
                    g.append(20 * np.log10((p @ e) / (p @ p)))
                    d.append((p @ e) / np.sqrt((p @ p) * (e @ e)))
                s += ", song: lag %d samples, without the added sounds lowest second %.4f, gain %.2f dB, spread %.2f dB" % (lag, min(d), np.median(g), max(g) - min(g))
                assert abs(lag) < 1500 and min(d) > .995 and max(g) - min(g) < .2, s
        print(s)


if __name__ == "__main__":
    game()
    if "final" in sys.argv:
        final()
