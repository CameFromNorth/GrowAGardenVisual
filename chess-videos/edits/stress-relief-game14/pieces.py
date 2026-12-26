"""The sketched set: our own outlines, solid ink for Black, outlined on white paper for White. Unit square 0..100, y up."""
import numpy as np
import skia

from hand import INK, _spline, cut, paint, parse, path_of, seed, stroke, wobble

# right half from the base to the top; mirrored
HALF = {
 "P": "0,8! 28,8! 28,15! 20,20 12,29 9,40! 17,43! 17,49! 9,51! 17,60 17,70 10,79 0,82",
 "R": "0,8! 33,8! 33,17! 24,22! 20,30 18,52! 19,58! 28,64! 28,84! 17,84! 17,76! 6,76! 6,84! 0,84",
 "B": "0,8! 31,8! 30,15! 14,19! 12,26 10,36! 19,39! 19,45! 11,47! 21,56 21,68 12,82 3,89! 6,94 0,99",
 "Q": "0,8! 32,8! 32,16! 23,21! 19,30 16,40! 24,43! 24,49! 19,52! 37,82! 23,68! 19,92! 9,70! 0,96",
 "K": "0,8! 32,8! 32,16! 23,21! 18,30 16,39! 25,42! 25,48! 18,50! 31,62 32,74 20,81 5,79! 5,85! 12,85! 12,92! 5,92! 5,99! 0,99",
}
KNIGHT = ("-29,8! 32,8! 32,16! 26,20! 28,36 25,60 15,77 6,85! 3,96! -5,86! -15,80 -23,68 -34,54! -37,46 -33,39 -25,38! -17,44 -6,46! "
          "-6,40 -17,30 -23,20! -29,16! -29,8")
IN = {
 "P": ["-17,46! 17,46", "-22,15! 22,15"], "R": ["-24,64! 24,64", "-23,21! 23,21", "-17,55! 17,55"],
 "B": ["-19,42! 19,42", "-22,15! 22,15", "2,80! 12,64"], "Q": ["-24,46! 24,46", "-23,20! 23,20"],
 "K": ["-25,45! 25,45", "-23,20! 23,20", "0,79! 0,56", "-14,66! 0,56! 14,66"],
 "N": ["-19,67! -14,69", "-32,46! -30,47", "8,80 17,64 19,44", "-24,18! 25,18"],
}


def outline(k):
    if k == "N":
        p = parse(KNIGHT, 4)[0]
    else:
        r = parse(HALF[k], 4)[0]
        p = np.r_[r, (r * [-1, 1])[::-1][1:]]
    return p


def draw(cv, sym, cell, v, amp=1.0, frac=1.0):
    """Piece centred in a cell x cell square whose lower middle is (cell/2, cell)."""
    k = sym.upper()
    s = cell / 100 * 0.97
    f = lambda p: np.stack([cell / 2 + p[:, 0] * s, cell * 0.985 - p[:, 1] * s], 1)
    o = f(outline(k))
    b = wobble(o, 0.9 * amp, seed(sym, v), 40)
    b[-1] = b[0]
    path = path_of(b, True)
    inner = [f(parse(t, 4)[0]) for t in IN[k]]
    if sym.isupper():
        cv.drawPath(path, paint((253, 251, 246), 0, 1, False, True))
        cv.save()
        cv.clipPath(path, skia.ClipOp.kIntersect, True)
        for i in range(5):                                       # light side shading
            x = cell * (0.60 + 0.055 * i)
            stroke(cv, [np.array([[x, cell * 0.95], [x + cell * 0.16, cell * 0.5]])], (110, 110, 118), 1.6, 0.55, 1.0, seed(sym, v, "s", i), True, False)
        cv.restore()
        cv.drawPath(path, paint(INK, 4.6, 1, False))
        cv.drawPath(path_of(wobble(o, 1.7 * amp, seed(sym, v, 9), 40), True), paint(INK, 1.6, 0.75, False))
        stroke(cv, inner, INK, 2.8, 0.95, 0.8 * amp, seed(sym, v, "i"), False, False)
    else:
        cv.drawPath(path, paint((250, 248, 243), 7.5, 0.95, False))      # bare paper round the ink keeps it off the hatching
        cv.drawPath(path, paint(INK, 0, 1, False, True))
        cv.drawPath(path, paint(INK, 3.4, 1, False))
        cv.save()
        cv.clipPath(path, skia.ClipOp.kIntersect, True)
        for i in range(9):                                       # scribbled ink: lighter gaps between the strokes
            y = cell * (0.10 + 0.1 * i)
            stroke(cv, [np.array([[cell * 0.1, y + cell * .16], [cell * 0.5, y + 2], [cell * 0.9, y - cell * 0.12]])], (88, 98, 146), 1.7, 0.42, 1.3, seed(sym, v, "f", i), False, False)
        cv.restore()
        stroke(cv, inner, (246, 244, 240), 3.0, 0.95, 0.7 * amp, seed(sym, v, "i"), False, False)
