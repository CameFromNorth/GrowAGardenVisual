"""Checks: moves against the PGN, grid landings, claims, then the finished files (picture landings, song offset and gain, peak, decode)."""
import json, subprocess, sys
from pathlib import Path
import chess, chess.pgn, numpy as np
import script as S
ROOT = S.ROOT; G = S.game(); g = chess.pgn.read_game(open(S.PGN)); b = g.board()
for m, nd in zip(G, g.mainline()):
    assert b.san(nd.move) == m["san"]; b.push(nd.move)
assert len(G) == 82 and b.is_checkmate() and G[-1]["after"] == b.piece_map() and b.result() == g.headers["Result"] == "0-1"
print("ok 82 plies legal, in order, final position = PGN, mate; result 0-1;", b.fen())
gap = np.diff(S.LAND); fast = np.nonzero(gap < 1)[0]
print("ok fast plies", len(fast), "consecutive", bool(np.all(np.diff(fast) == 1)), "gap %.3f s" % (.5 * S.P))
print("ok checks in a row:", [(m["n"], m["san"], m["run"], "disc" if m["disc"] else "") for m in G if m["checkers"]])
mat = lambda c: sum(S.VAL[p.symbol().upper()] for p in b.piece_map().values() if p.color == c)
assert (mat(True), mat(False)) == G[-1]["hp"] == (14, 19); print("ok hp = material", G[-1]["hp"])
q = {m["n"]: "".join(sorted(p.symbol() for p in m["after"].values() if p.symbol().upper() not in "PK")) for m in G}
print("ok team during b65-74.4:", {q[n] for n in range(59, 69)})
for n in (31, 32, 33):
    bb = chess.Board(None); [bb.set_piece_at(s, p) for s, p in G[n - 1]["after"].items()]; assert bb.is_attacked_by(True, bb.pieces(chess.QUEEN, False).pop())
print("ok queen attacked during its caption")


def pcm(f):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True).stdout
    return np.frombuffer(r, np.float32).reshape(-1, 2).astype(float)


if len(sys.argv) > 1:
    import pyloudnorm as pyln
    from audio import tp
    f = ROOT / "edits/private/fischer-arcade.mp4"; a = pcm(f); s = pcm(S.SONG)
    print("song file lufs %.2f true peak %.2f dBTP" % (pyln.Meter(48000).integrated_loudness(a), tp(a)))
    for t in (1, 20, 40, 60):
        x = a[t * 48000:t * 48000 + 24000, 0]; best = max(((np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y), o, np.dot(x, y) / np.dot(y, y)) for o in range(-1500, 1501, 1) for y in [s[t * 48000 + o:t * 48000 + o + 24000, 0]]))
        print(f"  at {t}s: corr {best[0]:.4f} offset {best[1] / 48:.2f} ms gain {20 * np.log10(best[2]):.2f} dB")
    x = pcm(ROOT / "edits/out/fischer-arcade_sfx.mp4"); print("sfx file lufs %.2f true peak %.2f" % (pyln.Meter(48000).integrated_loudness(x), tp(x)))
    for p in (f, ROOT / "edits/out/fischer-arcade_silent.mp4", ROOT / "edits/out/fischer-arcade_sfx.mp4"):
        e = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "null", "-"], capture_output=True, text=True).stderr
        i = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames,duration,pix_fmt", "-of", "json", str(p)], capture_output=True, text=True).stdout)["streams"]
        print(p.name, "decode errors:", len(e.splitlines()), [{k: v for k, v in q.items()} for q in i], round(p.stat().st_size / 1e6, 1), "MB")
    # landing frames measured in the picture: the ticker text changes on the frame a move lands
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vf", "crop=520:84:280:1500,scale=130:21", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    v = np.frombuffer(r, np.uint8).reshape(-1, 21, 130, 3).astype(float); d = np.abs(np.diff(v, axis=0)).mean((1, 2, 3)); err = []
    for m in G:
        k = m["t"] * 30; w = range(int(k) - 3, int(k) + 5); j = max(w, key=lambda n: d[n - 1]); err.append((j / 30 - m["t"]) * 1000)
    print("landings in the picture minus beat (ms): min %.0f max %.0f mean %.0f" % (min(err), max(err), np.mean(err)), "outliers", [(G[i]["san"], round(e)) for i, e in enumerate(err) if abs(e) > 34])
