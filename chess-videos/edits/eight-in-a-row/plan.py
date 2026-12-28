"""eight-in-a-row: every time and word of the film, in beats of the song, and the game (moves.json, made by table.py)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build/edits/eight-in-a-row"
CLIPS = ROOT / "build/edits/two-guns/clips"
SONG = ROOT / "music_in/montagem-signal-ultra-slowed.mp3"
PGN = ROOT / "edits/games/two-guns-composed.pgn"
FPS, W, H = 30, 1080, 1920
SQ, BX, BY = 135.0, 0.0, 520.0                          # board at zoom 1: full width
T, P0 = .65270, 0.0                                     # beat k of the song at P0 + k T seconds
B0, B1 = 88, 161
NF = round((B1 - B0) * T * FPS)
DUR = NF / FPS
SONG_IN = P0 + B0 * T


def t_of(b):
    return (b - B0) * T


def b_of(t):
    return B0 + t / T


def f_of(b):
    return t_of(b) * FPS


# ---- pictures that are not the board: first and last beat ----------------------------------------------------------------------------------
HOOK, ROW, END = (88, 91), (91, 94), (153, 161)
SLAM, TOPPLE = (147.7, 149.25), (151.5, 153)            # Rh8 mate in 3D; between them the position from above
VOLLEY = (144, 147.7)
FALL = 94.0                                             # the board falls into place
STOP = (141.0, 143.4)                                   # the bass is gone: black and white
MEN = ["a7", "b7", "c7", "d7", "e7", "f7", "g7", "h7"]
ROW_IN = 117.35                                         # the row of eight steps in, when the words above the board have gone
GUNS = (109.0, 112.0)
TAG0, NO = 119.3, 121.0
CREDIT = "game composed by CamefromXegave"
# ---- words: first beat, last beat, lines (text, blue?, size), where --------------------------------------------------------------------------
WORDS = [
    (88.0, 90.95, [("he had", 0, 170), ("mate in one.", 1, 226)], "photo"),
    (91.05, 93.9, [("he said no.", 0, 206), ("twelve times.", 1, 212)], "photo"),
    (98.0, 102.0, [("he waited", 0, 124), ("in the corner.", 0, 146)], "top"),
    (109.0, 111.6, [("gun one.", 1, 226)], "top"),
    (112.0, 113.9, [("gun two.", 1, 226)], "top"),
    (115.0, 117.35, [("only he", 0, 124), ("stopped the mate.", 0, 140)], "top"),
    (121.0, 121.95, [("no.", 1, 250)], "mid"),
    (122.1, 125.8, [("he wanted", 0, 132), ("all eight.", 1, 206)], "low"),
    (141.0, 142.52, [("you can stop", 0, 124), ("one gun.", 0, 160)], "top"),
    (142.6, 143.95, [("not two.", 1, 244)], "top"),
    (153.1, 160.9, [("he got", 0, 170), ("all eight.", 1, 262)], "photo"),
]
# ---- drawn strips over the empty part of the board: name, first and last beat, middle of the strip on the screen, height ---------------------
STRIPS = [("eyes", 121.0, 122.0, 1420, 340), ("knight", 126.0, 127.6, 1440, 330), ("bishop", 133.0, 134.1, 1410, 380), ("lob", 135.0, 136.2, 1410, 380)]
CLIP0 = dict(volley=4, eyes=10, knight=7, bishop=8, lob=8)                                  # file picture with which a clip begins (the eyes blaze up on 13, the knight is taken on 9, a7 on 10)


def moves():
    m = json.load(open(HERE / "moves.json"))
    for i, r in enumerate(m):
        r["i"], r["t"] = i, t_of(r["beat"])
    return m


def tags(m):
    """the twelve times: (ply index of the king's move, beat on, beat struck through)"""
    out = [(i, r["beat"], m[i + 1]["beat"]) for i, r in enumerate(m[:-1]) if i % 2 == 1 and r["mate_in_one"] and not m[i + 1]["san"].endswith("#")]
    out[0] = (out[0][0], TAG0, NO)
    return out


def beaten(m):
    """square of the seventh rank -> beat at which its man falls"""
    out, left = {}, {q for q in MEN}
    for r in m[33:]:
        if r["takes"] and r["to"] in left:
            out[r["to"]] = r["beat"]
            left.discard(r["to"])
    return out


if __name__ == "__main__":
    m = moves()
    print("%.2f s, %d frames, song from %.3f s" % (DUR, NF, SONG_IN), "| tags", len(tags(m)), "| falls", beaten(m))
