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
    assert not any(m["piece"] == "k" for m in g[:15]) and g[10]["san"] == "O-O" and not any(m["san"].startswith("O") for m in g if m["i"] % 2)      # White castled at ply 11; the black king stayed on e8 until ply 16
    k = q.king(chess.BLACK)
    free = {chess.square_name(s): sorted(chess.square_name(a) for a in q.attackers(chess.WHITE, s)) for s in q.attacks(k) if not (q.piece_at(s) and q.piece_at(s).color == chess.BLACK)}
    # through the king: d8 lies behind him on the bishop's line
    r = q.copy()
    r.remove_piece_at(k)
    cov = {s: sorted(chess.square_name(a) for a in r.attackers(chess.WHITE, chess.parse_square(s))) for s in free}
    assert set(free) == {"d8", "e6", "f6", "f7"} and cov == {"d8": ["g5"], "f6": ["g5"], "e6": ["c4"], "f7": ["c4"]}, cov
    r = pgn.board()
    for m in list(pgn.mainline_moves())[:20]:
        r.push(m)
    assert r.turn == chess.WHITE and r.san(chess.Move.from_uci("h5g5")) == "Qg5+"
    r.push_uci("h5g5")
    assert [r.san(m) for m in r.legal_moves] == ["hxg5"] and len(san) == 23                # 12 moves; from here two moves, and he has no other answer
    print("'in 12 moves': 12.Bxg5 is mate; 'in two moves': after 11.Qg5+ hxg5 is the only legal move and 12.Bxg5 is mate")
    assert P.LAND == [*range(2, 23), 26, 30] and min(np.diff(P.LAND)) * P.BEAT >= .5
    print("moves: 23 plies = PGN, mate by the bishop on g5; captures", caps, "; flight squares", cov)
    print("pace: %.3f s a move, one move a beat; landings (s):" % P.BEAT, " ".join("%.2f" % m["t"] for m in g))
    # the picture: the flat board changes in the frame of the beat; moving piece, target and king are inside it
    import comp as C
    import flat
    fl = flat.Flat(C.heart, C.TILE[0])
    bad, worst = [], 0
    for m, f in zip(g[:21], fl.land):
        assert fl.state(f)[0] == m["i"] + 1 and fl.state(f - 1)[0] == m["i"]
        worst = max(worst, abs(f / P.FPS - m["t"]))
        for df in (-10, -5, 0, 10):
            z, x, y = fl.cam(P.b_of((f + df) / P.FPS))
            q = flat.SQ * z
            kx, ky = fl.king(f + df)
            for w, (i, j) in [("king", (kx, ky))] + ([("from", flat.cell(a)) for a, _ in m["slides"]] if df < 0 else []) + ([("to", flat.cell(b)) for _, b in m["slides"]]):
                if x + i * q < -.04 * q or x + (i + 1) * q > P.W + .04 * q or y + (j + .8) * q > P.H:
                    bad.append((df, m["san"], w, round(x + i * q), round(x + (i + 1) * q), round(y + (j + 1) * q)))
    a = P.frame_of(flat.AGAIN)
    assert fl.state(a - 12)[:2] == (22, None) and fl.state(a - 1)[:2] == (22, 22) and fl.state(a)[0] == 23
    full = np.mean([fl.cam(b)[1] >= -1 for b in np.arange(P.FILMS["glass-heart"]["first"] + 1, 24, .05)])
    print("flat board: the mate is played again on beat %d; whole width in the picture %.0f %% of the time" % (flat.AGAIN, full * 100))
    print("every position appears within %.0f ms of its beat; king, moving piece and target square in the picture:" % (worst * 1000), bad or "always")


def final():
    sys.path.insert(0, str(P.ROOT))
    from engine2 import audio as A
    whole = sound(P.SONG)
    for film, k in P.FILMS.items():
        if not (P.ROOT / f"edits/private/{film}.mp4").exists():
            print(film, "not made")
            continue
        nf = P.NF - P.frame_of(k["start"])
        a = int(round(P.song_second(film) * 48000))
        ref = whole[:, a:a + int(round(nf / P.FPS * 48000))]
        files = [(P.ROOT / f"edits/private/{film}.mp4", "song")]
        if not film.endswith("-b"):
            files += [(P.ROOT / f"edits/out/{film}_sfx.mp4", "sfx"), (P.ROOT / f"edits/out/{film}_silent.mp4", None)]
        for f, au in files:
            one(A, f, au, ref, nf, film)


def one(A, f, au, ref, nf, film):
    j = json.loads(ff("ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(f)).stdout)["streams"]
    v = next(s for s in j if s["codec_type"] == "video")
    s_ = [s for s in j if s["codec_type"] == "audio"]
    err = ff("ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-").stderr
    assert (v["width"], v["height"], v["pix_fmt"], v["r_frame_rate"], v["codec_name"]) == (1080, 1920, "yuv420p", "30/1", "h264"), v
    assert int(v["nb_read_frames"]) == nf and not err, (v["nb_read_frames"], nf, err)
    assert bool(s_) == bool(au) and all(s["codec_name"] == "aac" for s in s_)
    s = f"{f.name}: 1080x1920 30 fps h264 yuv420p, {nf} frames ({nf / P.FPS:.2f} s), {f.stat().st_size / 1e6:.0f} MB, no decode errors"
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
            fx = sound(P.BUILD / f"{film}_added.wav").mean(0)
            fx = np.pad(fx, (0, max(0, len(z) + max(0, lag) - len(fx))))[max(0, lag):][:len(z)]
            g, c, d = [], [], []
            for i in range(0, len(r) - 47999, 48000):
                p, q, e = r[i:i + 48000], z[i:i + 48000], fx[i:i + 48000]
                g.append(20 * np.log10((p @ (q - e)) / (p @ p)))
                c.append((p @ q) / np.sqrt((p @ p) * (q @ q)))
                d.append((p @ (q - e)) / np.sqrt((p @ p) * ((q - e) @ (q - e))))
            s += ", song from %.3f s: lag %d samples, correlation %.4f (lowest second %.4f), without the added sounds lowest second %.4f, gain %.2f dB, spread %.2f dB" % (
                P.song_second(film), lag, (r @ z) / np.sqrt((r @ r) * (z @ z)), min(c), min(d), np.median(g), max(g) - min(g))
            assert abs(lag) < 1500 and min(d) > .99 and max(g) - min(g) < .2, s
    assert f.stat().st_size < 60e6, s
    print(s)


if __name__ == "__main__":
    game()
    if "final" in sys.argv:
        final()
