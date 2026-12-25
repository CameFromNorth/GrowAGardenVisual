"""check.py          moves = PGN, mate, every claim of the words, landings on the beat, king and moving piece in the picture
check.py final    also the finished files: size, frame count, decoding, the song in one piece at one gain"""
import json
import subprocess
import sys

import chess
import chess.pgn
import numpy as np

import plan as P


def ff(*a):
    return subprocess.run(a, capture_output=True, text=True)


def sound(f, *cut):
    x = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(x, np.float32).reshape(-1, 2).T.astype(np.float64)


def game():
    g, b = P.game()
    pgn = chess.pgn.read_game(open(P.PGN))
    san, q, caps = [], pgn.board(), []
    for m in pgn.mainline_moves():
        if q.is_capture(m):
            caps.append((len(san) + 1, q.piece_at(m.from_square).symbol(), q.piece_at(m.to_square).symbol()))
        san.append(q.san(m))
        q.push(m)
    assert [m["san"] for m in g] == san and len(g) == 23 and q.is_checkmate() and q.fen() == b.fen() and pgn.headers["Result"] == "1-0"
    assert caps == [(15, "N", "p"), (16, "k", "N"), (22, "p", "Q"), (23, "B", "p")], caps                       # his king took a knight, then his pawn took a queen, nothing else
    assert not any(m["piece"] == "k" for m in g[:15])                                                          # the king stays at home until ply 16
    k = q.king(chess.BLACK)
    free = {chess.square_name(s): sorted(chess.square_name(a) for a in q.attackers(chess.WHITE, s)) for s in q.attacks(k) if not (q.piece_at(s) and q.piece_at(s).color == chess.BLACK)}
    # through the king: d8 lies behind him on the bishop's line
    r = q.copy()
    r.remove_piece_at(k)
    cov = {s: sorted(chess.square_name(a) for a in r.attackers(chess.WHITE, chess.parse_square(s))) for s in free}
    assert set(free) == {"d8", "e6", "f6", "f7"} and cov == {"d8": ["g5"], "f6": ["g5"], "e6": ["c4"], "f7": ["c4"]}, cov
    assert P.LAND == [*range(2, 23), 26, 30] and min(np.diff(P.LAND)) * P.BEAT >= .5
    print("moves: 23 plies = PGN, mate by the bishop on g5; captures", caps, "; flight squares", cov)
    print("pace: %.3f s a move, one move a beat; landings (s):" % P.BEAT, " ".join("%.2f" % m["t"] for m in g))
    # the picture: does the renderer change the position in the frame of the beat, are king and moving piece inside
    import comp as C
    bo = C.Board()
    cam = P.CAMS["board"]
    bad, worst = [], 0
    for m, f in zip(g[:21], bo.land):
        worst = max(worst, abs(f / P.FPS - m["t"]))
        for df in (0, 8):
            b_ = P.b_of((f + df) / P.FPS)
            if b_ >= P.SHOTS[2][0]:
                continue
            z, cx, cy, sx, sy = C.key(b_)
            c = cam.px([(cx, cy, 0)])[0] / [P.BW, P.BH]
            kq = next(s for s, p in m["after"].items() if p == "k")
            for w, s in (("to", m["b"]), ("king", kq)):
                x, y = ord(s[0]) - 97 - 3.5, int(s[1]) - 4.5
                q_ = cam.px([(x - .4, y, 0), (x + .4, y, 0), (x, y, 1.0)]) / [P.BW, P.BH]
                q_ = ((q_ - c) * z + [sx, sy]) * [P.W, P.H]
                if q_[:, 0].min() < -12 or q_[:, 0].max() > P.W + 12 or q_[:, 1].min() < 0 or q_[:, 1].max() > 1700:
                    bad.append((m["san"], w, s, q_.round().tolist()))
    print("every position appears within %.0f ms of its beat; king and target square in the picture:" % (worst * 1000), bad or "always")


def final():
    sys.path.insert(0, str(P.ROOT))
    from engine2 import audio as A
    ref = sound(P.SONG)
    a = int(round(P.SONG_AT * 48000))
    n0 = int(round(P.DUR * 48000))
    ref = ref[:, a:a + n0]
    for f, au in ((P.ROOT / "edits/private/glass-heart.mp4", "song"), (P.ROOT / "edits/out/glass-heart_sfx.mp4", "sfx"), (P.ROOT / "edits/out/glass-heart_silent.mp4", None)):
        j = json.loads(ff("ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(f)).stdout)["streams"]
        v = next(s for s in j if s["codec_type"] == "video")
        s_ = [s for s in j if s["codec_type"] == "audio"]
        err = ff("ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-").stderr
        assert (v["width"], v["height"], v["pix_fmt"], v["r_frame_rate"], v["codec_name"]) == (1080, 1920, "yuv420p", "30/1", "h264"), v
        assert int(v["nb_read_frames"]) == P.NF and not err, (v["nb_read_frames"], err)
        assert bool(s_) == bool(au) and all(s["codec_name"] == "aac" for s in s_)
        s = f"{f.name}: 1080x1920 30 fps h264 yuv420p, {v['nb_read_frames']} frames, no decode errors"
        if au:
            y = sound(f)
            tp = A._true_peak_db(y.T)
            s += ", true peak %.2f dB" % tp
            assert tp <= -1.0, s
            if au == "song":
                n = min(ref.shape[1], y.shape[1])
                r, z = ref[:, :n].mean(0), y[:, :n].mean(0)
                k = np.fft.irfft(np.fft.rfft(z, 2 * n) * np.conj(np.fft.rfft(r, 2 * n)))
                lag = int(np.argmax(k))
                lag = lag - 2 * n if lag > n else lag
                r, z = (r[:n - lag], z[lag:]) if lag >= 0 else (r[-lag:], z[:n + lag])
                fx = sound(P.BUILD / "sfx_in_mix.wav").mean(0)
                fx = np.pad(fx, (0, max(0, len(z) + max(0, lag) - len(fx))))[max(0, lag):][:len(z)]
                g, c, d = [], [], []
                for i in range(0, len(r) - 47999, 48000):
                    p, q, e = r[i:i + 48000], z[i:i + 48000], fx[i:i + 48000]
                    g.append(20 * np.log10((p @ (q - e)) / (p @ p)))
                    c.append((p @ q) / np.sqrt((p @ p) * (q @ q)))
                    d.append((p @ (q - e)) / np.sqrt((p @ p) * ((q - e) @ (q - e))))
                s += ", song: lag %d samples, correlation %.4f (lowest second %.4f), without the added sounds lowest second %.4f, gain %.2f dB, spread %.2f dB" % (
                    lag, (r @ z) / np.sqrt((r @ r) * (z @ z)), min(c), min(d), np.median(g), max(g) - min(g))
                assert abs(lag) < 1500 and min(d) > .99 and max(g) - min(g) < .2, s
        print(s)


if __name__ == "__main__":
    game()
    if "final" in sys.argv:
        final()
