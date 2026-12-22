"""Dokulari uretir: parmak izli kil yuksekligi, boyali karton, ahsap. -> out/tex"""
import numpy as np, os
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
os.makedirs('out/tex', exist_ok=True); R = np.random.default_rng(7)
def noise(h, w, cell, rng=R, wrap=True):
    """doseli yumusak gurultu, ~[-1,1]"""
    n = gaussian_filter(rng.normal(size=(h, w)).astype(np.float32), (cell if hasattr(cell, '__len__') else (cell, cell)), mode='wrap'); return n / n.std() / 2.2
def fbm(h, w, cell, o=4):
    return sum(noise(h, w, cell / 2 ** i) * .55 ** i for i in range(o))
def kil():
    # ---------- kil: 2048px = 1.6 birim
    N = 2048; H = np.zeros((N, N), np.float32); ridge = np.zeros((N, N), np.float32)
    H += fbm(N, N, 90, 3) * .0065 + noise(N, N, 12) * .0011 + noise(N, N, 2.2) * .00055
    for i in range(30):
        cx, cy = R.uniform(0, N, 2); a = R.uniform(0, 6.28); rx = R.uniform(105, 135); ry = rx * R.uniform(1.25, 1.5); L = 260
        yy, xx = np.mgrid[-L:L, -L:L].astype(np.float32); u = (xx * np.cos(a) + yy * np.sin(a)); v = (-xx * np.sin(a) + yy * np.cos(a))
        wx = noise(2 * L, 2 * L, 34) * 13; wy = noise(2 * L, 2 * L, 34) * 13; U = u + wx; Vv = v + wy
        kind = R.integers(3); per = R.uniform(15.5, 19)
        if kind == 0: ph = np.sqrt(U ** 2 + (Vv * .62) ** 2)                      # sarmal
        elif kind == 1: ph = np.sqrt((U * 1.0) ** 2 + np.maximum(-(Vv - 25), 0) ** 2 * .5 + 60) + .10 * Vv  # ilmek
        else: ph = Vv + 60 * np.exp(-(U / 62) ** 2)                                # kemer
        w = np.sin(ph / per * 6.283); w = np.sign(w) * np.abs(w) ** .7
        e = np.sqrt((u / rx) ** 2 + (v / ry) ** 2) + noise(2 * L, 2 * L, 40) * .16; m = np.clip((1 - e) / .28, 0, 1); m = m * m * (3 - 2 * m)
        m *= np.clip(.75 + noise(2 * L, 2 * L, 22) * .8, .12, 1); s = R.uniform(.55, 1)
        iy = (np.arange(-L, L) + int(cy)) % N; ix = (np.arange(-L, L) + int(cx)) % N; g = np.ix_(iy, ix)
        keep = 1 - m * .75; ridge[g] = ridge[g] * keep + w * m * s; H[g] += -m * .0038 * s
    H += ridge * .00115
    for i in range(46):   # alet / tirnak cizikleri
        x, y = R.uniform(0, N, 2); a = R.uniform(0, 6.28); n = int(R.uniform(50, 210)); k = R.uniform(-.006, .006); dep = R.uniform(.0008, .0022)
        for j in range(n):
            x += np.cos(a); y += np.sin(a); a += k; f = np.sin(np.pi * j / n); X, Y = int(x) % N, int(y) % N
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    d2 = dx * dx + dy * dy; H[(Y + dy) % N, (X + dx) % N] -= dep * f * np.exp(-d2 / 3.) * .4
    lo, hi = H.min(), H.max(); print('kil yukseklik', lo, hi)
    Image.fromarray(((H - lo) / (hi - lo) * 65535).astype(np.uint16)).save('out/tex/kil_h.png'); open('out/tex/kil_h.txt', 'w').write(str(hi - lo))
    mot = np.clip(.5 + fbm(N, N, 60, 5) * .34, 0, 1); sp = noise(N, N, 5) + noise(N, N, 60) * .7; sp = np.clip((sp - 1.18) / .25, 0, 1)
    cav = np.clip(.5 - ridge * .5, 0, 1)
    Image.fromarray((np.stack([mot, sp, cav], -1) * 255).astype(np.uint8)).save('out/tex/kil_c.png')

# ---------- karton boya
def hexa(h): h = h.strip('#'); return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
def paint(name, a, b, W=2048, HH=2048, grad=True, seed=1, dabs=2600):
    r = np.random.default_rng(seed); yy = np.linspace(1, 0, HH)[:, None] * np.ones((1, W)); base = np.clip(yy + fbm(HH, W, 160, 3) * .22, 0, 1) if grad else np.clip(.5 + fbm(HH, W, 160, 3) * .4, 0, 1)
    img = hexa(a) * (1 - base[..., None]) + hexa(b) * base[..., None]; hh = np.zeros((HH, W), np.float32)
    for i in range(dabs):   # genis firca darbeleri
        x, y = r.uniform(0, W), r.uniform(0, HH); L = r.uniform(90, 300); wd = r.uniform(14, 34); an = r.normal(0, .35) + (0 if r.random() < .75 else 1.2)
        x0, x1 = int(max(0, x - L)), int(min(W, x + L)); y0, y1 = int(max(0, y - L * .7)), int(min(HH, y + L * .7))
        if x1 - x0 < 8 or y1 - y0 < 8: continue
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32); u = (X - x) * np.cos(an) + (Y - y) * np.sin(an); v = -(X - x) * np.sin(an) + (Y - y) * np.cos(an) + (u / L) ** 2 * r.uniform(-20, 20)
        br = r.uniform(.35, 1, 80); bri = br[np.clip(((v / wd + 1) * 39).astype(int), 0, 79)]
        m = np.clip((1 - np.abs(v) / wd) * 5, 0, 1) * np.clip((1 - np.abs(u) / L) * 3 , 0, 1) * bri; sh = r.normal(0, 9) + (bri - .7) * 14
        col = img[int(np.clip(y, 0, HH - 1)), int(np.clip(x, 0, W - 1))] + sh[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m[..., None] * .62) + col * m[..., None] * .62; hh[y0:y1, x0:x1] = hh[y0:y1, x0:x1] * (1 - m * .8) + bri * m * .8
    img += noise(HH, W, 1.2)[..., None] * 3; Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(f'out/tex/{name}.png')
    Image.fromarray((np.clip(gaussian_filter(hh, 1), 0, 1) * 65535).astype(np.uint16)).save(f'out/tex/{name}_h.png')
def wood(name, light, dark, n=6, W=2048, HH=2048, seed=3, gap=5):
    r = np.random.default_rng(seed); img = np.zeros((HH, W, 3), np.float32); hh = np.zeros((HH, W), np.float32); ph = HH // n
    for k in range(n):
        y0 = k * ph; h = ph if k < n - 1 else HH - y0; Y, X = np.mgrid[0:h, 0:W].astype(np.float32)
        warp = noise(h, W, (30, 260), r) * 34 + noise(h, W, (12, 90), r) * 6; f = Y + warp
        for _ in range(r.integers(0, 3)):  # budak
            kx, ky = r.uniform(0, W), r.uniform(.2, .8) * h; d = np.hypot((X - kx) / 2.6, Y - ky); f += 34 * np.exp(-(d / 42) ** 2) * np.sign(Y - ky + .1)
        g = .5 + .5 * np.sin(f / r.uniform(7, 11) + noise(h, W, (4, 120), r) * 1.3); g = g * .55 + (noise(h, W, (1.1, 60), r) * .5 + .5) * .45; t = r.uniform(-.12, .12)
        g = np.clip(g + t, 0, 1); img[y0:y0 + h] = hexa(dark) * (1 - g[..., None]) + hexa(light) * g[..., None]; hh[y0:y0 + h] = g * .5 + .4
        for q in range(gap): 
            a = (1 - q / gap); img[y0 + q] *= 1 - .85 * a; img[min(HH - 1, y0 + h - 1 - q)] *= 1 - .7 * a; hh[y0 + q] *= 1 - a; hh[min(HH - 1, y0 + h - 1 - q)] *= 1 - a
    st = np.clip(noise(HH, W, 70) - .75, 0, 1); img *= (1 - st * .35)[..., None]
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(f'out/tex/{name}.png'); Image.fromarray((np.clip(hh, 0, 1) * 65535).astype(np.uint16)).save(f'out/tex/{name}_h.png')
import sys
if __name__ == '__main__':
    J = {'fon_yesil': lambda: paint('fon_yesil', '#5c7466', '#93a684', seed=1), 'fon_pas': lambda: paint('fon_pas', '#8a4a36', '#c07f55', seed=2),
         'fon_mavi': lambda: paint('fon_mavi', '#34495c', '#6d8794', seed=3), 'fon_krem': lambda: paint('fon_krem', '#a98d63', '#d6c295', seed=4),
         'masa': lambda: wood('masa', '#a4703f', '#5a3319', 6), 'raf': lambda: wood('raf', '#b58650', '#6b4123', 3, seed=9), 'kil': kil}
    [J[k]() for k in sys.argv[1:]]
