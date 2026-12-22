"""Kareleri birlestirir: buyutme, film dokusu, elle yazilmis altyazi, ses miksi -> out/film.mp4"""
import json, os, random, subprocess, sys, math, numpy as np, soundfile as sf
from scipy.signal import fftconvolve
from PIL import Image, ImageDraw, ImageFont, ImageFilter
Z = json.load(open('zaman.json')); C = json.load(open('altyazi.json')); W, H, FPS = 1080, 1920, 12; src = sys.argv[1] if len(sys.argv) > 1 else 'out/kare'; dst = sys.argv[2] if len(sys.argv) > 2 else 'out/film.mp4'
N = [Z[f'n{i}'] for i in range(1, 9)]; ST = [sum(N[:i]) for i in range(9)]; TOT = ST[8]; R = np.random.default_rng(1)
FT = ImageFont.truetype('font/CaveatBrush.ttf', 100); CREAM = (255, 246, 222); COL = {'ÇİĞ': (255, 120, 104), 'PİŞMİŞ': (246, 176, 98), 'SAĞLIKLI': (170, 226, 140), 'PASTÖRİZE': (150, 205, 240), 'ŞEKERLİ': (246, 176, 98), 'KÖTÜSÜ': (255, 120, 104), 'İNSAN': (255, 214, 74), 'TARTIŞILIYOR': (255, 214, 74), 'HİÇ': (255, 120, 104), 'KÜÇÜLDÜ': (246, 176, 98), 'YASSILAŞMAYA': (246, 176, 98), 'DOLGUN': (170, 226, 140), 'YUVARLAKTI': (170, 226, 140)}
up = lambda s: s.replace('i', 'İ').replace('ı', 'I').upper()
def caption(words, shown, var, seed):
    """her harf hafif kayik; 3 ayri cizim donusumlu (kaynayan yazi)"""
    im = Image.new('L', (W, 360), 0); cl = Image.new('RGB', (W, 360), CREAM); d = ImageDraw.Draw(im); ws = [up(w) for w in words]; f = FT; sp = 26
    wl = lambda w: sum(d.textlength(c, f) + 2 for c in w)
    LL = [wl(w) for w in ws]; tw = lambda a: sum(LL[i] for i in a) + sp * len(a); hep = list(range(len(ws)))
    lines = [hep] if tw(hep) <= 930 else min(([hep[:k], hep[k:]] for k in range(1, len(ws))), key=lambda q: max(tw(q[0]), tw(q[1]))); lw = [tw(q) for q in lines]
    y = 180 - 56 * len(lines)
    for li, ln in enumerate(lines):
        x = (W - (lw[li] - sp)) / 2
        for i in ln:
            col = next((v for k, v in COL.items() if ws[i].strip('.,!?…') == k), CREAM)
            for j, c in enumerate(ws[i]):
                r = random.Random(f'{seed}{i}{j}{var}'); r0 = random.Random(f'{seed}{i}{j}')
                if i < shown:
                    t = Image.new('L', (190, 190), 0); ImageDraw.Draw(t).text((45, 25), c, 255, f); t = t.rotate(r0.uniform(-3.5, 3.5) + r.uniform(-1.1, 1.1), Image.BICUBIC); px, py = int(x - 45 + r.uniform(-1, 1)), int(y - 25 + r0.uniform(-4, 4) + r.uniform(-1, 1)); im.paste(255, (px, py), t); cl.paste(col, (px, py, px + 190, py + 190), t)
                x += d.textlength(c, f) + 2
            x += sp
        y += 112
    ol = im.filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.GaussianBlur(1.6)); sh = ol.filter(ImageFilter.GaussianBlur(11)); a = np.asarray(im, np.float32)[..., None] / 255; o = np.asarray(ol, np.float32)[..., None] / 255; s = np.roll(np.asarray(sh, np.float32), 8, 0)[..., None] / 255
    return np.asarray(cl, np.float32), a, np.clip(o * 1.2, 0, 1), s * .55
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); vig = 1 - .30 * np.clip((((xx / W - .5) / .72) ** 2 + ((yy / H - .47) / .78) ** 2), 0, 1.4)[..., None] ** 1.3
grain = [np.asarray(Image.fromarray((R.normal(0, 1, (H * 2 // 3, W * 2 // 3)) * 40 + 128).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32)[..., None] / 40 - 3.2 for _ in range(7)]
def look(p, k):
    im = Image.open(p).convert('RGB').resize((W, H), Image.LANCZOS).filter(ImageFilter.UnsharpMask(1.6, 55, 2)); a = np.asarray(im, np.float32); s = np.asarray(im.resize((W // 6, H // 6), Image.BILINEAR), np.float32); hi = Image.fromarray((np.clip(s - 150, 0, 255) * 1.6).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(9)).resize((W, H), Image.BICUBIC)
    a = a + np.asarray(hi, np.float32) * .16; x = a / 255; x = x * 1.06; x = np.clip(x, 0, 1.2); x = x + .025 * np.sin((x - .5) * np.pi); x = x * np.array([.995, 1.0, .99], np.float32) + np.array([.010, .008, .012], np.float32); lum = x.mean(-1, keepdims=True); x = lum + (x - lum) * .97
    return (x * vig * 255 + grain[k % 7] * (2.2 + 1.6 * (1 - lum))) 
def audio():
    SR = 48000; n = int(TOT / FPS * SR); v = np.zeros(n + SR, np.float32)
    for t, p in C['ses']: x, r = sf.read(p, dtype='float32'); assert r == SR; i = int(t * SR); v[i:i + len(x)] += x[: len(v) - i]
    v = v[:n]; mu = sf.read('out/muzik.wav', dtype='float32')[0]; ef = sf.read('out/efekt.wav', dtype='float32')[0]; fit = lambda x: np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n]; mu, ef = fit(mu), fit(ef)
    e = fftconvolve(np.abs(v), np.ones(2400) / 2400, 'same'); act = np.clip(e / (np.percentile(e, 90) * .22 + 1e-6), 0, 1); k = np.exp(-np.arange(int(.45 * SR)) / (.13 * SR)); act = fftconvolve(act, k / k.sum())[:n]; g = 1 - .58 * np.clip(act, 0, 1)
    rms = lambda x: np.sqrt((x ** 2).mean() + 1e-9); v = v / rms(v[np.abs(v) > .01]) * .13; mu = mu / rms(mu) * .060; mix = v[:, None] * np.array([1, 1]) + mu * g[:, None] + ef * .34 * (1 - .35 * np.clip(act, 0, 1))[:, None]
    f = int(.35 * SR); mix[-f:] *= np.linspace(1, 0, f)[:, None]; sf.write('out/miks_ham.wav', np.tanh(mix * 1.05), SR); subprocess.run('ffmpeg -v error -y -i out/miks_ham.wav -af loudnorm=I=-14:TP=-1.2:LRA=9,aresample=48000 out/miks.wav', shell=True, check=True)
if __name__ == '__main__':
    audio(); ff = subprocess.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i - -i out/miks.wav -vf fps=24 -c:v libx264 -preset medium -crf 20 -maxrate 9M -bufsize 18M -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a aac -b:a 224k -shortest -movflags +faststart {dst}', shell=True, stdin=subprocess.PIPE); cache = {}
    for g in range(TOT):
        k = next(i for i in range(8) if g < ST[i + 1]); x = look(f'{src}/s{k + 1}/{g - ST[k]:04d}.png', g); t = g / FPS + .02
        c = next((c for c in C['yazi'] if c['a'] <= t < c['b']), None)
        if c:
            sh = sum(1 for q in c['t'] if q <= t + .05); key = (c['a'], sh, (g // 2) % 3)
            if key not in cache: cache = {q: v for q, v in cache.items() if q[0] == c['a']}; cache[key] = caption(c['w'], sh, key[2], int(c['a'] * 100))
            cl, a, o, s = cache[key]; y0 = 1345; r = x[y0:y0 + 360]; r = r * (1 - s); r = r * (1 - o) + np.array([34, 20, 12], np.float32) * o; x[y0:y0 + 360] = r * (1 - a) + cl * a
        ff.stdin.write(np.clip(x, 0, 255).astype(np.uint8).tobytes())
    ff.stdin.close(); ff.wait(); print('bitti', TOT / FPS, 'sn', dst)
