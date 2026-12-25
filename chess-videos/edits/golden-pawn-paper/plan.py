"""The film as data.  Everything is timed in beats of the song (180.4 bpm)."""
from pathlib import Path

SLUG = NAME = "golden-pawn-paper"
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/golden-pawn-paper"
PGN = ROOT / "edits/games/charousek-wollner-1893.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 116.0, 76.0, 640.0                         # board: square size, left and top edge on screen

# ---- song -----------------------------------------------------------------------------------------------------------------
SONG = ROOT / "music_in/high-hopes-sped-up.mp3"
BEAT, ZERO, LEAD = 60 / 180.4, .073, .030               # beat k at ZERO + k * BEAT; the bass chorus enters on beat 96 (32.00 s)
B0, B1 = 30, 114
SONG_IN = ZERO + B0 * BEAT - LEAD
NF = round((B1 - B0) * BEAT * FPS)
DUR = NF / FPS
t_of = lambda b: ZERO + b * BEAT - SONG_IN
b_of = lambda t: (t + SONG_IN - ZERO) / BEAT
f_of = lambda b: t_of(b) * FPS

# ---- game -------------------------------------------------------------------------------------------------------------------
LAND = {1: 40, 2: 42, 17: 56, 18: 58}                   # 1.e4 e5 | sheets | 9.Nxf7 Rxf7
LAND.update({n: 24 + 2 * n for n in range(19, 33)})     # 10.e5 on 62 ... 16...Nc6 on 88
LAND.update({33: 90, 34: 93, 35: 96, 36: 103, 37: 108}) # the queen gives herself up | promotion on the entry of the bass | she is taken | mate
SHEETS = {45 + n - 2: n for n in range(2, 9)}           # beat -> board sheet with the position after move n (n = 2..8), torn off one after the other
COUNT = {**SHEETS, 55.2: 9}                             # the counter: the moves in which he only waits
RIP1, RIP2, SHUT, CLOSE = 38.0, 96.0, 101.5, 113.35     # first page torn | page rips open | closed again | the first page comes back
TRACK = {"e2": 39.6, "e3": 39.8, "e4": 40, "e5": 62, "e6": 66, "f7": 70, "e8": 96}     # yellow paper, stuck down when he arrives

# ---- words: (from, to, text, size, middle, yellow, tilt) ----------------------------------------------------------------------------
WORDS = [
    (29, 34, "nobody looked", 238, 232, 0, -1.6), (29, 34, "at him.", 238, 462, 1, 1.2),
    (34, 38.4, "he was only", 238, 232, 0, 1.2), (34.15, 38.4, "a pawn.", 238, 462, 1, -1.4),
    (40, 51.9, "one move.", 190, 224, 1, -1.3), (43.6, 51.9, "then he waited.", 146, 424, 0, 1.0),
    (52.2, 61.5, "the others fought", 150, 214, 0, -1.0), (56, 61.5, "and fell.", 190, 424, 0, 1.2),
    (62, 75.4, "in three steps", 190, 224, 0, -1.4), (70, 75.4, "he took a rook.", 190, 424, 1, .9),
    (76.6, 88.8, "one step from the end,", 134, 224, 0, 1.0), (78.6, 88.8, "he had to stop.", 180, 424, 1, -1.0),
    (90, 95.9, "the queen gave her life", 130, 224, 0, -.9), (91, 95.9, "to let him through.", 150, 424, 1, .8),
    (96.7, 101.6, "he became", 220, 232, 0, -1.4), (97.2, 101.6, "a queen.", 238, 462, 1, 1.0),
    (103, 107.6, "for one move.", 220, 330, 0, -1.2),
    (108, 113.75, "mate.", 270, 226, 1, -2.0), (108.45, 113.75, "through the door he left open.", 118, 458, 0, .8)]
SIGN = (109.2, 113.75, "CamefromXegave", 80, 590, 232)

# ---- camera on the board: (beat, world x that goes to screen x, zoom, screen x); the upper edge of the board stands still --------------------------
CAM = [(38, 540, 1.0, 540), (60.6, 540, 1.0, 540), (62, 590, 1.14, 548), (72, 600, 1.18, 546), (75.6, 540, 1.0, 540), (79.7, 540, 1.0, 540), (80.2, 600, 1.05, 551), (88.6, 610, 1.08, 548), (90, 620, 1.16, 544), (96, 620, 1.22, 542),
       (102, 620, 1.18, 544), (105, 620, 1.18, 544), (107, 540, 1.0, 540), (109, 540, 1.0, 540), (113.5, 552, 1.03, 544)]


def at(keys, b):
    if b <= keys[0][0]:
        return keys[0][1:]
    for p, q in zip(keys, keys[1:]):
        if p[0] <= b < q[0]:
            u = (b - p[0]) / (q[0] - p[0])
            u = u * u * (3 - 2 * u)
            return tuple(x + (y - x) * u for x, y in zip(p[1:], q[1:]))
    return keys[-1][1:]


def game():
    """(shown plies, final board, positions after every ply)"""
    import chess
    import chess.pgn
    g = chess.pgn.read_game(open(PGN))
    b, out, him, pos = g.board(), [], chess.E2, []
    snap = lambda: {s: q.symbol() for s, q in b.piece_map().items()}
    pos.append(snap())
    for i, m in enumerate(g.mainline_moves(), 1):
        assert m in b.legal_moves
        cap = m.to_square if b.is_capture(m) else None
        before, p, san, h0, castle = snap(), b.piece_at(m.from_square), b.san(m), him, b.is_castling(m)
        b.push(m)
        him = m.to_square if m.from_square == him else None if m.to_square == him else him
        pos.append(snap())
        if i in LAND:
            assert not castle
            out.append(dict(ply=i, san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, before=before, after=snap(), check=b.is_check(), king=b.king(b.turn), land=LAND[i], him0=h0, him=him))
    return out, b, pos


if __name__ == "__main__":
    g, b, _ = game()
    print("%.3f s, %d frames, song from %.3f to %.3f" % (DUR, NF, SONG_IN, SONG_IN + DUR))
    print(" | ".join(f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']} {t_of(m['land']):.2f}" for m in g))
