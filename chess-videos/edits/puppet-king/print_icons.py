"""The board pieces: compact icons from solid.py, inked for 113 px squares.  3 boiled drawings each."""
import numpy as np
import cv2

import print_ink as I
import print_solid as S

SQ = 113
CELL = 156                                            # sprite box at 1x (piece may overlap its square a little)
UP = 2                                                # sprites are stored at 2x for clean zooms


GB = {}


def sprite(kind, white, boil=0, up=UP, k=3):
    """returns (alpha-less) Art at up x size: CELL*up square, base centre at (.5, .84) of the box"""
    n = CELL * up * k
    unit = SQ * up * k                                # px per board square
    eye_y = .34
    el = np.radians(17)
    d = 6
    tgt = np.array([0, .40, 0.])
    eye = tgt + d * np.array([0, np.sin(el), -np.cos(el)])
    key = (kind, up, k)
    if key not in GB:
        GB[key] = S.render([dict(kind=kind + 6, x=0, z=0, white=white, rot=0)], eye, tgt, W=n, H=n, ortho=n / unit, floor=False, light=(-.62, .70, -.50))
    g = GB[key]
    g["white"] = np.array([white, True])
    a = I.ink_scene(g, k=k, seed=17 * kind + (5 if white else 0), line=4.2 * up, crease=2.1 * up, crease_b=1.9 * up, hatch=5.6 * up, halo=0, board=False,
                    white_tone=.0, black_hi=.80, hl_feather=.5, mark=2.0, kn_hi=False, wob=.55 * up, boil=boil)
    return a, g


def paste_board(fen, boil=0, sq=SQ, tone=.36, pitch=9):
    import chess
    b = chess.Board(fen)
    n = sq * 8
    X, Y = np.meshgrid(np.arange(n), np.arange(n))
    dark = ((X // sq + Y // sq) % 2 == 1)
    lev = np.where(dark, tone, 0).astype(np.float32)
    im = 1 - I.dots(lev, pitch)
    e = np.minimum(np.minimum(X % sq, sq - 1 - X % sq), np.minimum(Y % sq, sq - 1 - Y % sq))
    im = np.minimum(im, 1 - .0 * (e < 1))
    im = np.pad(im, 60, constant_values=0.0)
    sp = {}
    for s_, p in b.piece_map().items():
        key = (p.piece_type, p.color)
        if key not in sp:
            a, _ = sprite(p.piece_type, p.color, boil)
            sp[key] = (cv2.resize(a.K, (CELL, CELL), interpolation=cv2.INTER_AREA), cv2.resize(a.O, (CELL, CELL), interpolation=cv2.INTER_AREA))
    for s_, p in sorted(b.piece_map().items(), key=lambda t: -chess.square_rank(t[0])):
        K, O = sp[(p.piece_type, p.color)]
        f, r = chess.square_file(s_), chess.square_rank(s_)
        x, y = 60 + int((f + .5) * sq - CELL / 2), 60 + int((7 - r + .5) * sq - CELL / 2)
        al = np.maximum(O, K)
        hal = np.clip(cv2.GaussianBlur(cv2.dilate(al, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))), (0, 0), .7), 0, 1)
        r_ = im[y:y + CELL, x:x + CELL]
        r_[:] = r_ * (1 - hal) + hal
        r_[:] = r_ * (1 - al) + al * (1 - K)
    return im


if __name__ == "__main__":
    im = paste_board("r5k1/ppp2r1p/3p3b/3Pn3/1n2PPp1/1P2K1P1/PBB1N2q/R2Q3R b - - 2 24")
    cv2.imwrite(str(S.BUILD / "icons_board.png"), (im * 255).astype(np.uint8))
