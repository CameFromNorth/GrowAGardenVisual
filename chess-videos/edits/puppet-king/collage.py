"""Everything printed or torn: old chess-book pages, diagrams, torn paper, halftone giants, the board, dust and grain.
python collage.py  -> build/edits/puppet-king/art/*.png (cached; delete to rebuild)"""
import math
import sys
from pathlib import Path

import chess
import chess.pgn
import cv2
import numpy as np
import skia

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ART = ROOT / "build/edits/puppet-king/art"
ART.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE.parent))
from photo_set import cutout                            # noqa: E402

import print_ink as I                                   # noqa: E402

F = {k: skia.Typeface.MakeFromFile(str(HERE / f"fonts/{v}")) for k, v in dict(reg="OldStandard-Regular.ttf", bold="OldStandard-Bold.ttf", ital="OldStandard-Italic.ttf", px="Jersey20-Regular.ttf").items()}
GAME = chess.pgn.read_game(open(ROOT / "edits/games/polugaevsky-nezhmetdinov-1958.pgn"))
SQ, UP = 118, 2                                         # board square on screen, texture scale


def fens():
    b, out = GAME.board(), []
    out.append(b.fen())
    for m in GAME.mainline_moves():
        b.push(m)
        out.append(b.fen())
    return out


def moves_text(a=0, z=46):
    b, out = GAME.board(), []
    for i, m in enumerate(GAME.mainline_moves()):
        s = b.san(m)
        if a <= i < z:
            out.append((f"{i // 2 + 1}. " if i % 2 == 0 else "") + s)
        b.push(m)
    return out


# ------------------------------------------------------------------ printed diagrams (our own inked pieces)
_ic = {}


def icon(pt, white, px):
    key = (pt, white)
    if key not in _ic:
        import print_icons as P
        f = ART / f"icon_{pt}_{int(white)}.npy"
        if not f.exists():
            a, _ = P.sprite(pt, white)
            np.save(f, np.stack([np.maximum(a.K, 0), np.maximum(a.O, a.K)]).astype(np.float32))
        _ic[key] = np.load(f)
    s = px * 156 / 113
    n = int(round(s))
    return [cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA) for x in _ic[key]]


def diagram(fen, sq=40):
    """ink coverage (0..1) of a book diagram: hatched dark squares, double frame"""
    n = sq * 8
    X, Y = np.meshgrid(np.arange(n), np.arange(n))
    dark = (X // sq + Y // sq) % 2 == 1
    p = max(4.0, sq / 9)
    h = np.abs(((X + Y) / math.sqrt(2) / p) % 1 - .5) * p
    k = np.clip(.62 - h + .5, 0, 1) * dark
    b = chess.Board(fen)
    pad = sq // 2
    k = np.pad(k, pad)
    for s, pc in sorted(b.piece_map().items(), key=lambda t: -chess.square_rank(t[0])):
        K, O = icon(pc.piece_type, pc.color, sq)
        m = K.shape[0]
        x, y = pad + int((chess.square_file(s) + .5) * sq - m / 2), pad + int((7 - chess.square_rank(s) + .5) * sq - m / 2)
        d = np.clip(cv2.GaussianBlur(cv2.dilate(O, np.ones((3, 3))), (0, 0), .7), 0, 1)
        y0, x0 = max(0, y), max(0, x)
        r = k[y0:y + m, x0:x + m]
        hh, ww = r.shape
        o, kk, dd = O[y0 - y:, x0 - x:][:hh, :ww], K[y0 - y:, x0 - x:][:hh, :ww], d[y0 - y:, x0 - x:][:hh, :ww]
        r[:] = r * (1 - np.maximum(dd, o)) + kk
    out = np.zeros_like(k)
    out[:] = k
    for w, o in ((2, pad - 3), (1, pad - 8)):
        cv2.rectangle(out, (o, o), (out.shape[1] - 1 - o, out.shape[0] - 1 - o), 1.0, w)
    return out


# ------------------------------------------------------------------ pages
PROSE = ("The king is a fighting piece, but only when the board is quiet. In the middle game he needs a roof, and a roof is made of pawns. Once the pawns have moved they do not come back. "
         "Black has given up the centre and taken the dark squares instead. Every exchange must now be measured against one question: who comes first? "
         "White is better developed on paper. On the board his pieces look at each other. The knight on e5 looks at everything. "
         "A check is a question that must be answered. When there is only one answer, it is no longer a question. "
         "It is easy to count material and hard to count time. The attacker counts moves, the defender counts pieces, and only one of them is right. "
         "The quiet move is the most difficult one to find, because nothing on the board asks for it. "
         "He who leaves home without his cloak should not complain about the weather. The same is true of kings. ")


def page(seed, w=1000, h=1400, dia=(), a=0, z=46, head=True, col=2, size=25):
    """one typeset page: RGB-less float image 0..1 (1 = paper)"""
    r = np.random.default_rng(seed)
    s = skia.Surface(w, h)
    c = s.getCanvas()
    c.clear(skia.ColorWHITE)
    P = skia.Paint(Color=skia.ColorBLACK, AntiAlias=True)
    fr, fb, fi = (skia.Font(F[k], size) for k in ("reg", "bold", "ital"))
    m = 70
    y0 = 96
    if head:
        t = skia.Font(F["reg"], 22)
        c.drawString("RSFSR CHAMPIONSHIP, SOCHI 1958", m, 62, t, P)
        n = str(int(r.integers(80, 240)))
        c.drawString(n, w - m - t.measureText(n), 62, t, P)
        c.drawLine(m, 74, w - m, 74, skia.Paint(Color=skia.ColorBLACK, StrokeWidth=1.4))
        T = skia.Font(F["bold"], 40)
        ti = "Polugaevsky \u2013 Nezhmetdinov"
        c.drawString(ti, (w - T.measureText(ti)) / 2, 132, T, P)
        y0 = 190
    gap = 44
    cw = (w - 2 * m - gap * (col - 1)) / col
    dia = list(dia)
    words = []
    mv = moves_text(a, z)
    pr = PROSE.split()
    k = int(r.integers(0, len(pr)))
    while len(words) < 1500:
        j = int(r.integers(6, 14))
        q = int(r.integers(0, max(1, len(mv) - j)))
        words += [(x, fb) for x in mv[q:q + j]]
        for _ in range(int(r.integers(26, 60))):
            words.append((pr[k % len(pr)], fr if r.random() > .02 else fi))
            k += 1
        words.append(("\n", None))
    lh = size * 1.22
    wi = 0
    for ci in range(col):
        x0 = m + ci * (cw + gap)
        y = y0
        slots = sorted(r.uniform(.05, .7, 1)) if dia else []
        while y < h - 60:
            if dia and slots and y > y0 + slots[0] * (h - y0 - cw - 120):
                fen = dia.pop(0)
                slots.pop(0)
                sq = int(cw / 9.05)
                d = diagram(fen, sq)
                im = np.repeat((255 * (1 - d))[..., None], 4, -1).astype(np.uint8)
                im[..., 3] = 255
                c.drawImage(skia.Image.fromarray(im.copy(order="C")), x0 + (cw - d.shape[1]) / 2, y - 6)
                y += d.shape[0] + 26
                f2 = skia.Font(F["ital"], size * .9)
                cap = "Sochi, 1958"
                c.drawString(cap, x0 + (cw - f2.measureText(cap)) / 2, y, f2, P)
                y += lh * 1.4
                continue
            line, wid, sp = [], 0, fr.measureText(" ")
            br = False
            while wi < len(words):
                t, f = words[wi]
                if t == "\n":
                    wi += 1
                    br = True
                    break
                q = f.measureText(t)
                if wid + q + sp * len(line) > cw:
                    break
                line.append((t, f, q))
                wid += q
                wi += 1
            if not line:
                y += lh * .5
                if wi >= len(words):
                    break
                continue
            g = sp if br or len(line) < 2 else (cw - wid) / (len(line) - 1)
            x = x0
            for t, f, q in line:
                c.drawString(t, x, y, f, P)
                x += q + g
            y += lh
    a_ = s.toarray()[..., 0].astype(np.float32) / 255
    k_ = 1 - a_
    n = I.vnoise(h, w, 3.2, seed + 1)                    # letterpress: uneven, slightly spread ink
    k_ = np.clip(cv2.GaussianBlur(k_, (0, 0), .75) * (1.18 + .20 * n), 0, 1)
    paper = .80 + .035 * I.vnoise(h, w, 260, seed + 2, 2) + .022 * I.vnoise(h, w, 2.4, seed + 3) - .05 * np.clip(I.vnoise(h, w, 420, seed + 4), 0, 1)
    e = np.minimum.reduce([np.broadcast_to(np.arange(w)[None], (h, w)), np.broadcast_to(np.arange(w)[None, ::-1], (h, w)), np.broadcast_to(np.arange(h)[:, None], (h, w)), np.broadcast_to(np.arange(h)[::-1, None], (h, w))])
    paper = paper - .16 * np.exp(-e / 60)
    return np.clip(paper * (1 - .90 * k_), 0, 1).astype(np.float32)


# ------------------------------------------------------------------ paper that has been torn
def frac(n, seed, cells=(180, 60, 20, 7), amps=(1, .5, .28, .16)):
    r = np.random.default_rng(seed)
    x = np.arange(n)
    y = np.zeros(n)
    for c, a in zip(cells, amps):
        k = np.arange(-1, n // c + 3)
        y += a * np.interp(x, k * c + r.uniform(0, c), r.uniform(-1, 1, len(k)))
    return y


def torn(h, w, seed, amp=14, inset=26, fibre=9, sides="lrtb"):
    """(alpha, fibre) maps of a torn sheet: fibre = the white core that shows along the tear"""
    d = np.full((h, w), 1e6, np.float32)
    d2 = d.copy()
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    for i, s in enumerate("lrtb"):
        if s not in sides:
            continue
        n = h if s in "lr" else w
        o = inset + amp * frac(n, seed + i)
        p = o + fibre * (1.0 + .9 * frac(n, seed + 40 + i, (70, 22, 8, 4)))
        q = X if s == "l" else w - 1 - X if s == "r" else Y if s == "t" else h - 1 - Y
        o, p = (o[:, None], p[:, None]) if s in "lr" else (o[None], p[None])
        d = np.minimum(d, q - o)
        d2 = np.minimum(d2, q - np.maximum(o + 1, p))
    return np.clip(d + .5, 0, 1).astype(np.float32), np.clip(.5 - d2, 0, 1).astype(np.float32)


def rgba(v, a):
    v = np.clip(v * 255, 0, 255).astype(np.uint8)
    return np.dstack([v, v, v, np.clip(a * 255, 0, 255).astype(np.uint8)])


def sheet(v, seed, amp=14, inset=26, fibre=9, sides="lrtb"):
    a, f = torn(*v.shape, seed, amp, inset, fibre, sides)
    n = I.vnoise(*v.shape, 3, seed + 9)
    return rgba(v * (1 - f) + (.95 + .05 * n) * f, a)


def halftone(im, pitch=11, lo=.03, hi=.62, angle=30, gamma=.9):
    """photo cut-out -> newsprint: white dots on black"""
    v = (im[..., 0] / 255.) ** gamma
    a = im[..., 3] / 255.
    d = I.dots(np.clip(lo + (hi - lo) * v, 0, 1).astype(np.float32), pitch, angle)
    return rgba(cv2.GaussianBlur(d, (0, 0), .6) * .92 + .03, a)


# ------------------------------------------------------------------ the board
M_L, M_T, M_B = 24, 50, 40                              # paper margins around the squares (screen px)


def board():
    u, s = UP, SQ * UP
    W, H = (SQ * 8 + 2 * M_L) * u, (SQ * 8 + M_T + M_B) * u
    x0, y0 = M_L * u, M_T * u
    pap = .915 + .020 * I.vnoise(H, W, 420, 3, 2) + .016 * I.vnoise(H, W, 3.0, 4) + .010 * I.vnoise(H, W, 40, 5)
    X, Y = np.meshgrid(np.arange(W), np.arange(H))
    ix, iy = (X - x0) // s, (Y - y0) // s
    on = (ix >= 0) & (ix < 8) & (iy >= 0) & (iy < 8)
    dark = on & ((ix + iy) % 2 == 1)
    tone = I.dots(np.full((H, W), .46, np.float32) + .05 * I.vnoise(H, W, 300, 7), 6.2 * u, 45)
    grey = .615 - .105 * cv2.GaussianBlur(tone, (0, 0), .9) + .020 * I.vnoise(H, W, 3.0, 8) + .018 * I.vnoise(H, W, 500, 9)
    e = np.minimum(np.minimum((X - x0) % s, s - 1 - (X - x0) % s), np.minimum((Y - y0) % s, s - 1 - (Y - y0) % s)) + .8 * I.vnoise(H, W, 9, 10)
    k = np.clip((e - .2) / 1.6, 0, 1)                   # printed squares: slightly uneven edges
    v = np.where(dark, pap * (1 - k) + grey * k, pap)
    fr = np.maximum(np.maximum(x0 - X, X - (x0 + 8 * s - 1)), np.maximum(y0 - Y, Y - (y0 + 8 * s - 1)))
    v = np.where((fr > 3 * u) & (fr <= 4.4 * u), .16, v)
    im = skia.Image.fromarray(rgba(v, np.ones_like(v)).copy(order="C"))
    sf = skia.Surface(W, H)
    c = sf.getCanvas()
    c.drawImage(im, 0, 0)
    ft = skia.Font(F["bold"], 21 * u)
    for i in range(8):
        for t, x, y, dk in (("abcdefgh"[i], x0 + (i + 1) * s - 15 * u, y0 + 8 * s - 6 * u, i % 2 == 0), (str(8 - i), x0 + 5 * u, y0 + i * s + 19 * u, i % 2 == 1)):
            c.drawString(t, x, y, ft, skia.Paint(Color=skia.Color(*([238] * 3 if dk else [120] * 3)), AntiAlias=True))
    v = sf.toarray()[..., 0].astype(np.float32) / 255
    pad = 16 * u
    v = np.pad(v, pad, mode="reflect")
    a, f = torn(*v.shape, 21, amp=3.2 * u, inset=9 * u, fibre=3.0 * u)
    v = v * (1 - f) + (.97 + .03 * I.vnoise(*v.shape, 3, 22)) * f
    return rgba(v, a), pad


# ------------------------------------------------------------------ build all
def save(name, im):
    cv2.imwrite(str(ART / f"{name}.png"), im[..., [2, 1, 0, 3]] if im.ndim == 3 else im, [cv2.IMWRITE_PNG_COMPRESSION, 2])


def have(*n):
    return all((ART / f"{x}.png").exists() for x in n)


def build():
    fs = fens()
    if not have("board"):
        b, pad = board()
        save("board", b)
    for i, (seed, dia, kw) in enumerate(((11, [fs[18], fs[27]], {}), (12, [fs[33]], dict(a=10)), (13, [fs[40], fs[13]], dict(a=20)), (14, [], dict(col=1, size=34, head=True)), (15, [fs[44]], dict(a=24, col=1, size=30)))):
        if not have(f"page{i}"):
            save(f"page{i}", sheet(page(seed, dia=dia, **kw), 60 + i))
    if not have("bigdia"):                               # one very large printed diagram, position after 23...Nb4
        d = diagram(fs[46], 150)
        p = .82 + .03 * I.vnoise(*d.shape, 200, 5, 2) + .02 * I.vnoise(*d.shape, 3, 6)
        save("bigdia", sheet(np.pad(np.clip(p * (1 - .88 * d), 0, 1), 40, constant_values=.82).astype(np.float32), 71, inset=20))
    for name, a in dict(g_knight=("knight", "white", dict(yaw=20, pitch=-6, lens=40)), g_queen=("queen", "white", dict(pitch=-10, lens=35)), g_rook=("rook", "black", dict(yaw=12, pitch=-14, lens=30)),
                        g_bishop=("bishop", "white", dict(yaw=-10, pitch=-8, lens=40)), g_pawn=("pawn", "black", dict(pitch=-8, lens=40)), g_knight2=("knight", "black", dict(yaw=200, pitch=-4, lens=40))).items():
        if not have(name):
            save(name, halftone(cutout(a[0], a[1], light="side" if a[1] == "white" else "studio", size=1300, spp=48, **a[2]), 11))
    # torn strips of text for the edges
    for i in range(3):
        if not have(f"strip{i}"):
            pg = page(30 + i, 1500, 520, col=3, head=False, a=6 * i, z=40)
            save(f"strip{i}", sheet(pg[60:460], 80 + i, amp=20, inset=34, fibre=12))


if __name__ == "__main__":
    import time
    t = time.time()
    build()
    print("collage", round(time.time() - t, 1), "s")
