"""glass-heart: every time of the film, in beats of the song, the words, the cameras and the game itself.

The song is 79.43 bpm (beat 0.75533 s; 119.1 is only the dotted 4:3 pattern of the hook). Half bars sit at 134.272 + 1.51067 n (n = 0, 8, 9, 12 ... 18 within 15 ms):
134.27 the section begins, 146.36 break (four kicks at 147.41, 147.87, 148.46, 148.92), 149.38 the last and hardest entry of the hook, 152.40 the sub bass.
Film beat 0 = 129.740 s of the song, so: ply k on beat k + 1, 11.Qg5+ = break (beat 22), 11...hxg5 = entry (beat 26), 12.Bxg5 mate = sub bass (beat 30)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/edits/glass-heart"
PGN = ROOT / "edits/games/zukertort-anderssen-1865.pgn"
SONG = ROOT / "music_in/can-you-feel-my-heart-sped-up.mp3"
FPS, W, H = 30, 1080, 1920
BEAT = 1.51067 / 2
SONG_AT = 134.272 - 6 * BEAT                             # second of the song at film time 0
NF = 900                                                 # 39.7 beats
END = NF / FPS / BEAT
DUR = NF / FPS
t_of = lambda b: b * BEAT
b_of = lambda t: t / BEAT

LAND = [*range(2, 23), 26, 30]                           # beat on which every ply lands
GLIDE = 9                                                # frames from square to square
FLEE, SILENCE, BREAK, MATE = 17, 22, 26, 30              # the king leaves home, the queen stands in front of him, she breaks, his heart stops
KICKS = [(147.41 - SONG_AT) / BEAT, (147.87 - SONG_AT) / BEAT, (148.455 - SONG_AT) / BEAT, (148.915 - SONG_AT) / BEAT]        # beats 23.4, 24.0, 24.8, 25.4

LAST = 31.5                                              # the last heartbeat
CRACK = (32.35, 33.3)

# which picture is shown: beat from, name
SHOTS = [(0, "home"), (1.4, "board"), (23, "face"), (BREAK, "break"), (31.5, "king"), (34.0, "above"), (38.0, "after")]


class Cam:
    """the same camera for Blender and for everything that is painted afterwards. lens for a 36 mm wide sensor"""
    def __init__(s, loc, to, lens, w=1080, h=1920, f=None, focus=None):
        import numpy as np
        s.loc, s.to, s.lens, s.w, s.h, s.f, s.focus = np.array(loc, float), np.array(to, float), lens, w, h, f, focus
        s.fw = (s.to - s.loc) / np.linalg.norm(s.to - s.loc)
        s.rt = np.cross(s.fw, [0, 0, 1])
        s.rt /= np.linalg.norm(s.rt)
        s.up = np.cross(s.rt, s.fw)

    def px(s, p, w=None):
        """points (n, 3) -> pixels (n, 2) of a picture w wide"""
        import numpy as np
        w = w or s.w
        d = np.atleast_2d(np.asarray(p, float)) - s.loc
        z = d @ s.fw
        k = s.lens / 36 * w
        return np.stack([w / 2 + k * (d @ s.rt) / z, w * 8 / 9 - k * (d @ s.up) / z], -1)

    def rays(s, w, h, box=None):
        """direction per pixel, scaled so that  loc + depth * ray  is the point (depth = distance along the view axis)"""
        import numpy as np
        x0, y0, x1, y1 = box or (0, 0, w, h)
        x, y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        k = s.lens / 36 * w
        return (s.fw + ((x - w / 2) / k)[..., None] * s.rt - ((y - h / 2) / k)[..., None] * s.up).astype(np.float32)


import math                                              # noqa: E402
_el = math.radians(60)
BW, BH = 1206, 2144                                      # the board film is rendered a little larger than the picture
CAMS = dict(
    board=Cam((0, .30 - 25 * math.cos(_el), .2 + 25 * math.sin(_el)), (0, .30, .2), 99, BW, BH),
    face=Cam((5.5, -3.2, 3.25), (1.60, 1.20, .86), 80, f=.55, focus=(2.1, .9, .8)),
    king=Cam((2.9, -1.0, 2.35), (.62, 2.45, .92), 85, f=.70, focus=(.5, 2.4, .9)),
    home=Cam((3.0, -.30, 2.75), (.60, 3.42, .92), 85, f=.70, focus=(.5, 3.4, .9)),
    above=Cam((0, .55 - 25 * math.cos(math.radians(70)), 25 * math.sin(math.radians(70))), (0, .55, 0), 99),
)
LIGHT = dict(                                            # per shot: where the long strip stands, strengths
    board=dict(),
    face=dict(back=(0, 13, 1.9), power=dict(back=1.7, left=0, right=.8, front=.6)),
    king=dict(back=(0, 13, 1.9), power=dict(back=1.7, left=0, right=.6, front=.6)),
    above=dict(),
    home=dict(back=(0, 13, 1.9), power=dict(back=1.7, left=0, right=.6, front=.6)),
)


def beats_of_heart():
    """when the heart beats: once a beat at home, twice as fast on the run, on the four kicks in the break, and one last time at the mate"""
    h = [float(b) for b in range(-1, FLEE)]
    h += [FLEE + .5 * k for k in range(0, 10)]           # 17 ... 21.5
    h += [22.0] + KICKS
    h += [26 + .5 * k for k in range(9)] + [LAST]        # 26 ... 30, and once more
    return h


# words: in, out, lines; a line is a list of (word, beat, colour)
TEXT = [
    (0, 5.4, [[("he", 0, "w"), ("had", 0, "w"), ("a", 0, "w"), ("heart", 0, "r")], [("of", .9, "w"), ("glass.", 1.2, "w")]]),
    (17, 20.6, [[("he", 17, "w"), ("took", 17.4, "w"), ("a", 17.8, "w"), ("knight.", 18, "r")]]),
    (26.5, 29.6, [[("he", 26.5, "w"), ("took", 27, "w"), ("a", 27.5, "w"), ("queen.", 27.5, "r")]]),
    (31.4, 38.0, [[("then", 31.5, "w"), ("his", 31.75, "w"), ("heart", 32, "r")], [("stopped.", 32.8, "w")]]),
]


def frame_of(b):
    return round(b * BEAT * FPS)


def tau(f):
    """the clock of the splinters at film frame f: bursts, almost stands still, rushes down before the mate, almost stands still again"""
    f0, f1, f2 = frame_of(BREAK), frame_of(BREAK + 3.25), frame_of(MATE)
    d = f - f0
    if d <= 0:
        return 0.0
    v = .060 * min(d, 1) + .045 * min(max(d - 1, 0), 1) + .025 * min(max(d - 2, 0), 1) + .0055 * max(d - 3, 0)
    if f > f1:
        n = min(f, f2) - f1
        v += .0022 * n * (n + 1) / 2
    if f > f2:
        v += .004 * (f - f2)
    return v


def break_frames():
    """frames of the splinters that are rendered: all of them, every second one while time almost stands still (comp.py fills the gap). Coarse to fine."""
    f0, f1, f2 = frame_of(BREAK), frame_of(MATE), frame_of(SHOTS[4][0])
    fr = [f for f in range(f0 - GLIDE + 1, f2 + 1) if not (f0 + 5 < f < frame_of(BREAK + 3.25) and (f - f0) % 2)]
    return sorted(fr, key=lambda f: (min(k for k, s in enumerate((8, 4, 2, 1)) if (f - f0) % s == 0), f))


def game():
    import chess
    import chess.pgn
    g = chess.pgn.read_game(open(PGN))
    b, out = g.board(), []
    for i, m in enumerate(g.mainline_moves()):
        assert m in b.legal_moves and not b.is_en_passant(m)
        before = {chess.square_name(s): q.symbol() for s, q in b.piece_map().items()}
        san, cap, p = b.san(m), b.is_capture(m), b.piece_at(m.from_square).symbol()
        sl = [(chess.square_name(m.from_square), chess.square_name(m.to_square))]
        if b.is_kingside_castling(m):
            r = san and m.to_square // 8 + 1
            sl.append((f"h{r}", f"f{r}"))
        b.push(m)
        out.append(dict(i=i, san=san, a=sl[0][0], b=sl[0][1], slides=sl, piece=p, cap=cap, before=before,
                        after={chess.square_name(s): q.symbol() for s, q in b.piece_map().items()}, land=LAND[i], t=t_of(LAND[i])))
    return out, b


if __name__ == "__main__":
    g, b = game()
    assert len(g) == len(LAND) == 23 and b.is_checkmate()
    print("frames", NF, "seconds %.3f" % DUR, "song %.3f to %.3f" % (SONG_AT, SONG_AT + DUR), "kicks", [round(k, 2) for k in KICKS])
    for m in g:
        print(m["i"] + 1, m["san"], m["slides"], m["land"], "%.2f s" % m["t"], "frame %.1f" % (m["t"] * FPS), "x" if m["cap"] else "")
