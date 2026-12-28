"""Our own pixel lettering for the name tag (drawn for this film: 5 cells wide, chunky, open bowls)."""
import cv2
import numpy as np

GLYPH = dict(
    a=["     ", "     ", " ### ", "    #", " ####", "#   #", " ####", "     "],
    n=["     ", "     ", "#### ", "#   #", "#   #", "#   #", "#   #", "     "],
    d=["    #", "    #", " ####", "#   #", "#   #", "#   #", " ####", "     "],
    e=["     ", "     ", " ### ", "#   #", "#####", "#    ", " ####", "     "],
    r=["     ", "     ", "# ## ", "##  #", "#    ", "#    ", "#    ", "     "],
    s=["     ", "     ", " ####", "#    ", " ### ", "    #", "#### ", "     "])


def word(t, cell):
    """alpha picture of a word, cell = px of one pixel of the letters"""
    g = np.hstack([np.pad(np.array([[c == "#" for c in r] for r in GLYPH[c]]), ((0, 0), (0, 1))) for c in t])[:, :-1]
    k = 8
    a = np.kron(g, np.ones((k, k))).astype(np.float32)
    return cv2.resize(a, None, fx=cell / k, fy=cell / k, interpolation=cv2.INTER_AREA if cell < k else cv2.INTER_LINEAR)
