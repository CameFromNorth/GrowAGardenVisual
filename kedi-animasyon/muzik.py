"""Muzik (FluidSynth + GM sesleri) ve elde uretilen efektler -> out/muzik.wav, out/efekt.wav"""
import json, subprocess, sys, math, numpy as np, mido, soundfile as sf
from scipy.signal import butter, sosfilt
Z = json.load(open('zaman.json')); FPS = 12; SR = 48000; B = .5   # 120 bpm
N = [Z[f'n{i}'] for i in range(1, 9)]; ST = [sum(N[:i]) / FPS for i in range(9)]; TOT = ST[8] + .5
ev = []
P = dict(piz=45, fag=70, kla=71, glo=9, cel=8, bas=32, git=24, mar=12, sus=0)
CH = {k: i + (1 if i >= 9 else 0) for i, k in enumerate(P)}
nm = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
def m(s): a = nm[s[0]] + (1 if '#' in s else -1 if 'b' in s[1:] else 0); return a + 12 * (int(s[-1]) + 1)
R = np.random.default_rng(3)
def note(i, p, t, d=.4, v=80): t = max(0, t + R.normal(0, .006)); vv = int(np.clip(v + R.normal(0, 5), 1, 120)); p = m(p) if isinstance(p, str) else p; ev.append((t, 1, CH[i], p, vv)); ev.append((t + d, 0, CH[i], p, 0))
def drum(p, t, v=60): ev.append((max(0, t + R.normal(0, .005)), 1, 9, p, int(v + R.normal(0, 5)))); ev.append((t + .1, 0, 9, p, 0))
Am, Dm, E7, F, G, C = (['A2', 'A3', 'C4', 'E4'], ['D3', 'A3', 'D4', 'F4'], ['E2', 'G#3', 'B3', 'E4'], ['F2', 'A3', 'C4', 'F4'], ['G2', 'B3', 'D4', 'G4'], ['C3', 'G3', 'C4', 'E4'])
def oom(ch, t, v=70, shaker=True):   # iki vurus: bas - akor
    note('piz', ch[0], t, .3, v + 12); note('bas', ch[0], t, .35, v - 8)
    for q in ch[1:]: note('piz', q, t + B, .2, v - 12)
    if shaker: drum(70, t, 30); drum(70, t + B / 2, 22); drum(70, t + B, 38); drum(70, t + 1.5 * B, 22)
def mel(i, t, s, v=78, k=B / 2):
    for q in s.split():
        p, _, d = q.partition(':'); d = float(d or 1)
        if p != '-': note(i, p, t, d * k * .85, v)
        t += d * k
def loop(chs, a, b, **k):
    t, i = a, 0
    while t < b - .3: oom(chs[i % len(chs)], t, **k); t += 2 * B; i += 1
s = ST
loop([Am, Am, Dm, E7], s[0], s[1], v=66); mel('fag', s[0] + 2 * B, 'E3 F3 E3 D#3 E3:2 A2:2 - - B2 C3 B2:2', 70)
loop([Am, E7, Am, Dm, E7, Am], s[1], s[2], v=68); mel('kla', s[1] + B, 'A4 C5 B4 A4 G#4:2 E4:2 - - A4 B4 C5:2 B4 A4 F4:2 D4:2 - - E4 G#4 B4:2 A4:3', 58); mel('fag', s[1] + 12 * B, 'E3 D3 C3 B2 A2:3', 66)
loop([C, G, C, F, G], s[2], s[3], v=70); mel('glo', s[2] + B, 'E5 G5 C6:2 B5 A5 G5:2 - - F5 A5 G5:2 E5:2 C5:3', 52); mel('git', s[2], 'C4:2 E4:2 D4:2 G4:2 C4:2 E4:2 F4:2 D4:2', 46)
loop([Am, Dm, Am, E7], s[3], s[4], v=60); mel('fag', s[3] + 2 * B, 'E3:2 D3:2 C3:2 B2:2 A2:4', 64)
for j, k in enumerate(('yassi', None, None)): pass
y = s[3] + Z['yassi'] / FPS; [note('fag', q, y + .5 * j, .4, 82) for j, q in enumerate(('D3', 'C3', 'A#2'))]; note('fag', 'A2', s[3] + Z['kucul'] / FPS, .9, 84)
t = s[4]; i = 0; sil = s[4] + Z['dogmadi'] / FPS
seq = 'A5 E5 C5 E5 G#5 E5 B4 E5 A5 D5 F5 D5 G#5 E5 B4 E5 A5 E5 C5 E5 F5 C5 A4 C5 E5 B4 G#4 B4'.split()
while t < sil - .1: note('cel', seq[i % len(seq)], t, 1.1, 58 - 12 * (t - s[4]) / (sil - s[4])); t += B * (1 if t > s[4] + (sil - s[4]) * .6 else .5); i += 1
[note('bas', q, s[4] + 4 * B * j, 1.6, 46) for j, q in enumerate(('A2', 'E2', 'D2', 'E2')) if s[4] + 4 * B * j < sil - .5]
mel('mar', s[5], 'C5 C5 C5 E5:2 C5 E5 G5:3', 60, B / 3); [note('piz', q, s[5] + B * j * 2, .5, 70) for j in range(2) for q in C]; h = s[5] + Z['hayir'] / FPS
[note('fag', q, h + .22 * j, .22 if j < 3 else .8, 84) for j, q in enumerate(('G3', 'F#3', 'F3', 'E3'))]
loop([Am, Dm, E7, Am, F, Dm, E7], s[6], s[7], v=64); mel('kla', s[6] + 2 * B, 'E4 A4 C5:2 B4 A4 F4:2 - - G#4 B4 E5:2 D5 C5 B4:2 - - A4:2', 52); kd = s[6] + Z['kedi'] / FPS; [note('fag', q, kd + .9 + .25 * j, .25, 78) for j, q in enumerate(('B2', 'A#2', 'A2'))]
e = s[7] + Z['son'] / FPS; loop([C, G, F, G, C, F, G], s[7], e + .2, v=72); u = s[7] + Z['uret'] / FPS; mel('glo', u, 'C5 E5 G5 C6 E6:2 D6 C6 A5:2 G5:2 E5 G5 C6:3', 56); mel('git', s[7], 'C4 E4 G4 E4 D4 G4 B4 G4 C4 F4 A4 F4 D4 G4 B4 G4', 44)
fn = s[8] - .95; [note('piz', q, fn, .3, 86) for q in ('G2', 'G3', 'B3', 'F4')]; [note('piz', q, fn + B, .5, 96) for q in ('C3', 'E3', 'G3', 'C4', 'E4')]; [note('glo', q, fn + B, .8, 60) for q in ('C6', 'E6')]
mid = mido.MidiFile(ticks_per_beat=480); tr = mido.MidiTrack(); mid.tracks.append(tr); tr.append(mido.MetaMessage('set_tempo', tempo=500000))
for k, p in P.items(): tr.append(mido.Message('program_change', channel=CH[k], program=p)); tr.append(mido.Message('control_change', channel=CH[k], control=10, value=dict(piz=50, fag=78, kla=44, glo=88, cel=64, bas=64, git=30, mar=84, sus=64)[k])); tr.append(mido.Message('control_change', channel=CH[k], control=91, value=52))
last = 0
for t, on, ch, p, v in sorted(ev, key=lambda q: (q[0], q[1])): tk = int(t * 960); tr.append(mido.Message('note_on' if on else 'note_off', channel=ch, note=p, velocity=max(0, min(127, v)), time=max(0, tk - last))); last = max(last, tk)
mid.save('out/muzik.mid'); subprocess.run(['fluidsynth', '-ni', '-g', '.7', '-r', str(SR), '-F', 'out/muzik.wav', '/usr/share/sounds/sf2/FluidR3_GM.sf2', 'out/muzik.mid'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
# ------------------------------------------------ efektler
X = np.zeros((int(TOT * SR) + SR, 2), np.float32)
def bp(x, lo, hi): return sosfilt(butter(2, [lo, hi], 'band', fs=SR, output='sos'), x)
def add(x, t, g=1., pan=0.):
    i = int(max(0, t) * SR); x = np.asarray(x, np.float32)[: len(X) - i]; X[i:i + len(x), 0] += x * g * math.sqrt((1 - pan) / 2) * 1.2; X[i:i + len(x), 1] += x * g * math.sqrt((1 + pan) / 2) * 1.2
T = lambda d: np.arange(int(d * SR)) / SR
def plop(f=120, d=.22): t = T(d); return np.sin(2 * np.pi * (f * t + f * .5 * (1 - np.exp(-t * 30)) / 30 * 3)) * np.exp(-t * 26) * .8 + bp(R.normal(size=len(t)), 200, 1400) * np.exp(-t * 60) * .9
def tick(f=1500, d=.06): t = T(d); return (np.sin(2 * np.pi * f * t) * .4 + np.sin(2 * np.pi * f * 2.7 * t) * .2) * np.exp(-t * 90) + bp(R.normal(size=len(t)), 900, 5000) * np.exp(-t * 160) * .5
def popp(f=420, d=.10): t = T(d); return np.sin(2 * np.pi * (f * t + 1400 * t * t)) * np.exp(-t * 34) * np.minimum(1, t * 900) * .7
def whoosh(d=.35, lo=300, hi=2600): t = T(d); return bp(R.normal(size=len(t)), lo, hi) * np.sin(np.pi * t / d) ** 2 * .5
def paper(d=.16): t = T(d); return bp(R.normal(size=len(t)), 1800, 9000) * (np.abs(np.sin(t * 90)) ** 3) * np.exp(-t * 14) * .7
def squish(d=.24): t = T(d); return bp(R.normal(size=len(t)), 150, 900) * np.exp(-t * 14) * (1 + .8 * np.sin(2 * np.pi * 32 * t)) * 1.3
def boing(d=.5, f=190): t = T(d); return np.sin(2 * np.pi * f * t + 5 * np.sin(2 * np.pi * 9 * t) * np.exp(-t * 6)) * np.exp(-t * 7) * .4
def bubble(d, dens=16):
    x = np.zeros(int(d * SR))
    for _ in range(int(d * dens)): i = int(R.uniform(0, max(.01, d - .1)) * SR); p = popp(R.uniform(180, 480), .07) * R.uniform(.2, .7); x[i:i + len(p)] += p[: len(x) - i]
    return x
def sizzle(d): t = T(d); n_ = bp(R.normal(size=len(t)), 3500, 11000); return n_ * (.35 + .65 * np.clip(np.interp(t, np.linspace(0, d, int(d * 40) + 2), R.random(int(d * 40) + 2)) ** 3, 0, 1)) * np.minimum(1, t * 8) * np.minimum(1, (d - t) * 6) * .35
F_ = lambda k, f: ST[k] + f / FPS
add(whoosh(.45), F_(0, 0), .35, -.4); add(plop(105), F_(0, 5), .8, -.5); add(plop(125), F_(0, 7), .8, .5); add(sizzle(2.4), F_(0, 8), .35, .5)
for q in range(4): add(tick(700 + 130 * q), F_(1, Z['ayir'] + 2 * q), .35, (-1) ** q * .5)
def tebes(d=.15): t = T(d); return bp(R.normal(size=len(t)), 2200, 7500) * (.6 + .4 * np.sin(2 * np.pi * 55 * t)) * np.sin(np.pi * np.minimum(1, t / d)) ** .6 * .55
for i in range(8): add(tebes(.10 if i % 2 else .13), F_(1, 1 + 2 * i), .42, -.35 + .2 * (i // 2)); add(tick(900, .05), F_(1, 1 + 2 * i), .22)
add(paper(.3), F_(1, Z['ayir'] - 1), .5); add(whoosh(.45), F_(1, Z['doktor'] - 3), .45); add(boing(.4, 260), F_(1, Z['doktor'] + 2), .4)
for q in range(5): q == 2 or add(popp(320 + 60 * q, .11), F_(1, Z['yuzler'] + 2 * q), .7, (-.4, .2, 0, -.1, .5)[q])

for k, pn in (('cig', -.5), ('pismis', .5)): add(paper(), F_(1, Z[k] - 4), .5, pn); add(plop(110 if pn < 0 else 128), F_(1, Z[k] + 2), .9, pn)
add(sizzle(1.6), F_(1, Z['pismis'] + 3), .4, .5)
add(whoosh(.7), F_(2, 2), .35); d = Z['dolgun']; add(whoosh(.3), F_(2, d - 5), .3); add(tick(900), F_(2, d), .8, -.5); add(tick(960), F_(2, d) + .015, .8, .5); add(boing(), F_(2, d) + .05, .45)
add(paper(), F_(3, Z['ikinci']), .7)
for q in range(3): add(squish(), F_(3, Z['yassi'] + 6 * q), .9); add(tick(520 - 60 * q), F_(3, Z['yassi'] + 6 * q), .6)
add(popp(300, .14), F_(3, Z['kucul']), .8); add(whoosh(.22, 200, 1200), F_(3, Z['kucul']), .4)
add(whoosh(.8, 150, 1200), F_(4, Z['ucuncu'] - 6), .4); add(whoosh(.9, 150, 1000), F_(4, Z['dorduncu'] - 3), .4); w = T((Z['n5'] - Z['dogmadi']) / FPS + .2); add(bp(R.normal(size=len(w)), 250, 700) * (np.sin(np.pi * w / w[-1]) ** 2) * (.7 + .3 * np.sin(w * 5)) * .5, F_(4, Z['dogmadi'] - 2), .5)
for q in range(6): t = T(.5); add(np.sin(2 * np.pi * (2093 * 2 ** (q * 2 / 12)) * t) * np.exp(-t * 11) * .10, F_(5, 0) + q * .05, .6, -.4 + .16 * q)
hh = Z['hayir']; add(whoosh(.5, 500, 3000), F_(5, hh), .4, .3); 
for q, a in ((6, 1), (7.4, .5), (8.3, .3)): t = T(.5); add(sum(np.sin(2 * np.pi * f * t) * np.exp(-t * (7 + j * 3)) for j, f in enumerate((1320, 2790, 4510))) * .22 * a, F_(5, hh + q), .8, .5)
add(plop(80), F_(5, hh + 3), .5); add(whoosh(.6, 200, 1500), F_(5, hh + 4), .4)
dd = Z['n7'] / FPS; add(bubble(dd, 15), F_(6, 0), .45, -.45); add(plop(100), F_(6, 8), .7, -.4); add(boing(.4, 330), F_(6, 7), .4)
for q in range(6): add(popp(380 + 70 * q, .11), F_(6, Z['azal'] + 1 + 4 * q), .75, -.4 + .1 * q)
kk = Z['kedi']; t = T(.9); add(bp(R.normal(size=len(t)), 300, 900) * (t / .9) ** 2 * (1 + np.sin(2 * np.pi * 24 * t)) * .35, F_(6, kk + 3), .6, .3); add(whoosh(.28, 700, 3500), F_(6, kk + 14), .9, .4)
uu = Z['uret']
for q in range(3): add(plop(150), F_(7, uu + 6 * q), .35)
for q in range(7): add(popp(360 + 65 * q, .11), F_(7, uu + 1 + 2 * q), .7, -.6 + .2 * q)
add(tick(1200), F_(7, Z['pisir']), .5, .2); g = Z['son'] + 3; add(whoosh(.5, 500, 3500), F_(7, g), .4, .4); t = T(.22); add(np.sin(2 * np.pi * (300 * t - 520 * t * t)) * np.exp(-t * 9) * .8, F_(7, g + 9), .9, .4); add(boing(.4, 420), F_(7, g + 10), .35, .4)
sf.write('out/efekt.wav', X[: int(TOT * SR)], SR); print('muzik+efekt', round(TOT, 2), 'sn')
