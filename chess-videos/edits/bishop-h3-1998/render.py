"""The film: the words over the board, first and last picture.   render.py --beats 8,14,..  |  --draft  |  (full)   [--workers N] [--range f0,f1] [--dst name]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402
import board as BD                                      # noqa: E402
import render_core as R                                 # noqa: E402
from board import clamp, ease                           # noqa: E402
from draw import text                                   # noqa: E402


class Show(R.Show):
    def words(self, b):
        # the close-up of the first and the last frames reaches behind the words: dark up there
        e = max(1 - ease(clamp((b - P.OUT0) / (P.OUT1 - P.OUT0))), ease(clamp((b - P.BACK) / (P.B1 - P.BACK))))
        if e > 0:
            m = 1 - e * .99 * (1 - np.clip((self.yy - 575) / 130, 0, 1))
            self.R *= m
            self.G *= m
        if b < P.HOOK_OUT:
            self.say(b, BD.Cam(), P.HOOK)               # still and sharp from the first frame
            if b >= P.SC:
                self.say(b, BD.Cam(), P.WHY, slam=P.SC)
        if P.END <= b:
            self.say(b, BD.Cam(), P.RESIGNED, slam=P.END)
        if b < P.TAG_OUT:
            self.small(P.NAME_TAG, 1 - clamp((b - P.TAG_OUT + .3) / .3))
        if b >= P.SIGN_IN:
            self.small(P.SIGN, ease(clamp((b - P.SIGN_IN) / .4)))
        if b < P.END:
            super().words(b)

    def small(self, q, a):
        s, x, y, size, c = q
        text(self.R, self.G, s, x, y, size, R.INK[c], a * .92, over=True, wght=640, track=-.03)


R.Show = Show

if __name__ == "__main__":
    R.main()
