"""Secilen ses kayitlarindan sahne zamanlarini ve altyazilari cikarir -> zaman.json, altyazi.json"""
import json, re, sys, os, math, difflib, numpy as np, soundfile as sf, librosa
S = sys.argv[1]; Q = json.load(open(S + '/qc.json')); SEC = json.load(open('secim.json')); FPS = 12; os.makedirs('ses', exist_ok=True)
T = {'01': 'Bu iki kedinin tek farkı, yedikleri et.', '02': '1932. Doktor Pottenger, yüzlerce kediyi iki gruba ayırdı.', '03': 'Birine çiğ et verdi. Diğerine ise pişmiş.', '04': 'Çiğ et yiyen kedinin yüzü, dolgun ve yuvarlaktı.',
     '05': 'Ama pişmiş et yiyenlerde, daha ikinci nesilde, kafa yassılaştı. Ve küçüldü.', '06': 'Üçüncü neslin yavruları, sadece birkaç ay yaşayabildi. Dördüncü nesil ise, hiç doğmadı.', '10': 'Sonra aynı deneyi, bir de sütle yaptı. Dört gruba, dört farklı süt verdi.',
     '11': 'Ona göre, çiğ süt içen kediler sağlıklı kaldı.', '12': 'Pastörize süt içenlerin yavruları, iyi gelişemedi.', '13': 'En kötüsü ise, şekerli konserve süttü.', '14': 'Ama bunlar kediydi, insan değil. Ve bu deney, bugün hâlâ tartışılıyor.'}
BOL = {'01': [5, 2], '02': [3, 5], '03': [4, 3], '04': [5, 3], '05': [4, 3, 2, 2], '06': [3, 4, 3, 2], '10': [3, 4, 2, 4], '11': [2, 4, 2], '12': [4, 2], '13': [3, 3], '14': [3, 2, 3, 3]}
SAH = [['01'], ['02', '03'], ['04'], ['05'], ['06'], ['10'], ['11', '12', '13'], ['14']]; LEAD = [.30, .30, .25, .25, 1.05, .30, .30, .30]; TAIL = [.45, .55, .55, .75, 1.0, .75, .85, 1.75]
nz = lambda s: re.sub(r'[^\wçğıöşü]', '', s.replace('I', 'ı').replace('İ', 'i').lower())
def load(k):
    y, r = librosa.load(f'{S}/ses/{SEC[k]}.wav', sr=48000); e = librosa.feature.rms(y=y, frame_length=2048, hop_length=480)[0]; on = np.where(e > e.max() * .025)[0]; a = max(0, on[0] * 480 - 2400); lw = int(Q[SEC[k]]['w'][-1][2] * 100); es = np.convolve(e, np.ones(5) / 5, 'same')
    quiet = next((i for i in range(lw - 4, len(es)) if es[i] < e.max() * .05), len(es)); b = min(len(y), (quiet + 9) * 480); y = y[a:b].copy(); y[-2400:] *= np.linspace(1, 0, 2400); y[:480] *= np.linspace(0, 1, 480)
    v = np.abs(y); y = y / np.sqrt((y[v > .02] ** 2).mean()) * .12; p = f'ses/{k}.wav'; sf.write(p, y, 48000); off = a / 48000
    A, tm = '', []
    for w, s, e_, _ in Q[SEC[k]]['w']:
        c = nz(w); n = len(c)
        for i, q in enumerate(c): A += q; tm.append((s + (e_ - s) * i / max(1, n), s + (e_ - s) * (i + 1) / max(1, n)))
    ws = T[k].split(); B = ''.join(nz(w) for w in ws); mp = {}
    for bl in difflib.SequenceMatcher(None, A, B, autojunk=False).get_matching_blocks():
        for i in range(bl.size): mp[bl.b + i] = bl.a + i
    out, pos = [], 0
    for w in ws:
        n = len(nz(w)); hit = [(i - pos, mp[i]) for i in range(pos, pos + n) if i in mp]; j = max(0, hit[0][1] - hit[0][0]) if hit else None; out.append(None if j is None else tm[j][0] - off); pos += n
    for i, v in enumerate(out):
        if v is None: out[i] = out[i - 1] + .25 if i else 0.
    return p, len(y) / 48000, ws, [max(0., x) for x in out]
Z, ses, yazi, t0 = {}, [], [], 0.; cue = {}
for i, ls in enumerate(SAH):
    t = LEAD[i]
    for k in ls:
        p, d, ws, st = load(k); ses.append((round(t0 + t, 4), p)); cue[k] = [t + x for x in st]; q = 0
        for n in BOL[k]:
            a = t0 + t + st[q]; nx = st[q + n] if q + n < len(st) else d + .12; yazi.append(dict(a=round(a - .05, 3), b=round(t0 + t + nx - .06, 3), w=ws[q:q + n], t=[round(t0 + t + x, 3) for x in st[q:q + n]])); q += n
        t += d + {'02': .18, '11': .45, '12': .55}.get(k, 0)
    n = math.ceil((t + TAIL[i]) * FPS / 6 - .35) * 6; Z[f'n{i + 1}'] = n; Z[f'_son{i + 1}'] = round(t * FPS); t0 += n / FPS
f = lambda k, i: round(cue[k][i] * FPS)
Z.update(doktor=f('02', 1), yuzler=f('02', 3), ayir=f('02', 5), cig=f('03', 1), pismis=f('03', 6), dolgun=f('04', 5), ikinci=f('05', 5), yassi=f('05', 7), ucuncu=f('06', 0), dorduncu=f('06', 7), dogmadi=f('06', 10), sut=f('10', 5), grup=f('10', 7), kase=f('10', 9), sag=f('11', 6), past=f('12', 0), yavru=f('12', 3), kotu=f('13', 0), seker=f('13', 3), kediydi=f('14', 2), insan=f('14', 3), deney=f('14', 7), tartis=f('14', 10), son=Z['_son8'])
Z['kucul'] = max(f('05', 10), Z['yassi'] + 15)
json.dump(Z, open('zaman.json', 'w')); json.dump(dict(ses=ses, yazi=yazi), open('altyazi.json', 'w'), ensure_ascii=False, indent=0); print(Z); print('toplam', t0); [print(y['a'], y['b'], ' '.join(y['w'])) for y in yazi]
