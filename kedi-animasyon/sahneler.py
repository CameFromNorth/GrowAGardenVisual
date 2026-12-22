"""Sekiz sahne. Her sahne: kur() -> poz(f). 12 kare/sn, her kare tek tek poz verilip cekilir."""
import json, math, random, sys, os
sys.path.insert(0, '.')
import numpy as np, bpy
from sahne import *; import kukla as K, mats as M; from esya import *; from sdf import set_take
from kukla import Cat, Head, RAW, COOK, TABBY, GINGER, GREY, lerp, empty, tube, set_tube
FPS = 12; Z = json.load(open('zaman.json'))   # satir -> [baslangic, bitis] (sahne icinde sn), sure
rad = math.radians; pi2 = math.pi / 2
BW = dict(fur='#3a3432', stripe='#1d1a19', white='#e8e2d4', nose='#a8646a', inner='#b98482', iris='#b9c04a', rim='#4d6a30')
def J(seed, f, a=1.0): return float(np.random.default_rng([seed, int(f) + 1000]).normal()) * a
def key(f, ks, lin=False):
    if f <= ks[0][0]: return ks[0][1]
    for (a, x), (b, y) in zip(ks, ks[1:]):
        if f <= b:
            t = (f - a) / max(1e-6, b - a); t = t if lin else t * t * (3 - 2 * t); return x + (y - x) * t
    return ks[-1][1]
def pop(f, f0, n=5):
    """ele alinip konmus gibi: 0 -> 1.15 -> .95 -> 1"""
    t = f - f0; return 0.0001 if t < 0 else [.35, .85, 1.16, .95, 1.03, 1.0][min(5, int(t))]
def vis(o, v):
    for q in [o, *o.children_recursive]: q.hide_render = not v
def S(k): return Z[k]
def blinks(f, at): return next((v for b in at for d, v in ((0, .55), (1, 1.), (2, .5)) if f == b + d), 0.)
class Set:
    def __init__(s, dust=14, seed=1, k=1.0):
        s.s = reset(); s.L = lights(k); s.E = [l.data.energy for l in s.L]; s.cam = None; s.seed = seed
        me = None; s.dust = []; m = M.flat('#fff1d0', 1., name='toz', emit=.7); r = np.random.default_rng(seed)
        for i in range(dust):
            if me is None: bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1); o = bpy.context.object; me = o.data; me.materials.append(m)
            else: o = link(bpy.data.objects.new('toz', me))
            o.scale = (r.uniform(.0018, .0038),) * 3; s.dust.append((o, r.uniform((-1.6, -5., -.2), (1.6, .8, 3.4)), r.normal(0, .012, 3), r.uniform(0, 6)))
    def table(s, mat='masa', y1=1.6, w=9., d=9.):
        plane('masa', w, d, M.tex(mat, .5, .02), (0, y1 - d / 2, 0)); return s
    def back(s, tex, x=0, w=9., h=9., y=2.4, z=-1.2, rot=0, seed=3): return put(card('fon_' + tex, None, w, h, .03, seed, mat=M.tex(tex, .85, .03), wob=.02), (x, y, z), (0, 0, rot))
    def camera(s, loc, tgt, lens=50, f=2.2, focus=None): s.cam = camera(loc, tgt, lens, f, focus); return s.cam
    def shoot(s, f, loc, tgt, focus):
        """kamera elle itilir: her karede milimlik sapma"""
        s.cam.location = [v + J(31 + i, f, .0022) for i, v in enumerate(loc)]; aim(s.cam, tgt); s.cam.data.dof.focus_distance = (Vector(focus) - s.cam.location).length
        for l, e, q in zip(s.L, s.E, (1, 2, 3, 4)): l.data.energy = e * (1 + J(50 + q, f, .012))
        for o, p, v, a in s.dust: o.location = p + v * f + np.array([.03 * math.sin(f * .21 + a), 0, .03 * math.cos(f * .17 + a)])
def cat_life(c, f, seed, blink=(), sway=.0, tail=1.0, touch=3):
    """nefes, kuyruk, el temasi"""
    c.take((f // touch) + seed); c.set_tail(math.sin(f * .33 + seed) * .8 * tail, .06 + .05 * math.sin(f * .33 + seed + 1) * tail)
    br = 1 + .008 * math.sin(f * .42 + seed); c.body.scale = c.bib.scale = c.st.scale = (1 / br ** .5, 1, br); c.head.blink(blinks(f, blink))
def head_rot(c, x=0, y=0, z=0, f=0, seed=0): c.neck.rotation_euler = (rad(x + J(seed, f, .35)), rad(y + J(seed + 1, f, .35)), rad(z + J(seed + 2, f, .35)))
def string(name, parent=None): return tube(name, [(0, 0, 0), (0, 0, .5), (0, 0, 1)], .006, M.flat('#e9e2d0', .8, name='ip'), parent=parent, res=1)

# ---------------------------------------------------------------- 1: iki kedi
def s1():
    w = Set(seed=1).table(); w.back('fon_yesil', -2.42, 5.0, 8, 2.4, -1.2, 1, 3); w.back('fon_pas', 2.42, 5.0, 8, 2.36, -1.2, -1, 4)
    [tape(f'bant{i}', .42, .13, r, (.02 + J(i, 0, .02), 2.31, z)) for i, (z, r) in enumerate(((3.55, 8), (2.35, -11), (1.0, 5)))]
    a = Cat('a', RAW, TABBY); a.root.location = (-.80, .1, 0); a.side = -1; b = Cat('b', COOK, GINGER, thin=.6); b.root.location = (.84, .1, 0); b.side = 1
    ka = put(bowl('ka', '#5b7d5a', .44, .2), (-.74, -1.02, 0)); kb = put(bowl('kb', '#a3553c', .44, .2), (.78, -1.02, 0))
    ea = put(steak('ea'), sc=.74); eb = put(steak('eb', True), sc=.74); ia, ib = string('ia'), string('ib')
    st = [steam(f'bh{i}', .62, .055, i) for i in range(2)]; w.camera((0, -8, 1.8), (0, 0, 1.2), 50, 2.2)
    def poz(f):
        for e, i, x, d in ((ea, ia, -.74, 0), (eb, ib, .78, 2)):
            z = [2.9, 2.35, 1.75, 1.15, .68, .40, .46, .42][min(7, max(0, f - d + 1))]; sw = 7 * math.sin((f - d) * 1.1) * (z > .5)
            put(e, (x + sw * .006, -1.10, z), (-14 + J(3, f, .5), sw + (-9 if x < 0 else 8), 0)); i.location = (x + sw * .004, -1.05, z + .24); i.scale = (1, 1, 4); vis(i, f - d < 7)
        dn = f < 8
        la = key(f, [(0, .9), (3, .7), (7, -1), (15, -1), (18, 0), (24, 0), (27, -.2)]); lx = key(f, [(15, 0), (18, 1), (28, 1), (31, 0)])
        cat_life(a, f, 1, (9, 34)); cat_life(b, f, 5, (12, 30), tail=.6); a.head.look(lx, la, .62); b.head.look(-key(f, [(17, 0), (20, 1), (34, 1), (37, 0)]), key(f, [(0, .9), (4, .6), (9, -1), (17, -1), (20, -.1)]), .8)
        head_rot(a, key(f, [(0, -9), (3, -5), (7, 9), (15, 9), (19, 0)]), key(f, [(18, 0), (22, -6), (31, -6), (35, 3)]), key(f, [(15, 0), (19, 20), (28, 20), (32, 0)]), f, 10)
        head_rot(b, key(f, [(0, -9), (4, -5), (9, 10), (17, 10), (21, 3)]), key(f, [(20, 0), (24, 5), (36, 5)]), key(f, [(17, 0), (21, -22), (34, -22), (38, -4)]), f, 20)
        a.head.say(f in (24, 25, 26, 30, 31)); b.head.blink(max(blinks(f, (12, 30)), .22))
        for i, c in enumerate(st): g = key(f, [(9 + 2 * i, 0), (15 + 2 * i, 1)]); put(c, ((.50, 1.10)[i], -.95, .70), (0, 0, 0), (.5 + .5 * g, 1, max(.001, g))); steam_pose(c, f + 3 * i, g > 0)
        q = key(f, [(0, 0), (S('n1'), 1)], True); w.shoot(f, (0, -8.5 + .8 * q, 1.80 - .1 * q), (0, 0, .82), (0, -.55, 1.5))
    return poz
# ---------------------------------------------------------------- 2: doktor
def board(im, d):
    r = random.Random(4); f = ImageFont.truetype(F + 'PatrickHand-Regular.ttf', 58); W, H = im.size
    for _ in range(26): x, y = r.randint(0, W), r.randint(0, H); d.line([(x, y), (x + r.randint(60, 240), y + r.randint(-40, 40))], fill=(58, 80, 70), width=r.randint(8, 26))
def s2():
    w = Set(seed=2); plane('masa', 9, 6.5, M.tex('masa', .5, .02), (0, -2.75, 0)); put(mesh('kenar', box((0, .5, -.12), (4.5, .05, .12), .03), (-2, .4, -.3), (2, .6, .05), .03, M.flat('#5a3319', .5)), (0, 0, 0)); w.back('fon_krem')
    text_tex('out/tex/tahta.png', '1932', 1200, 700, 'CabinSketch-Bold.ttf', 430, (232, 230, 216), (44, 64, 56), seed=5)
    im = Image.open('out/tex/tahta.png'); im = Image.blend(im, im.filter(ImageFilter.GaussianBlur(9)), .25); im.save('out/tex/tahta.png')
    t = put(card('tahta', 'out/tex/tahta.png', 2.5, 1.46, .04, 6, wob=.004), (0, 2.2, 2.05), (0, 1.2, 0))
    # tebesirle yazma: her rakam iki hamlede cikar (ust yari, alt yari)
    text_tex('out/tex/tahta_bos.png', '', 1200, 700, 'CabinSketch-Bold.ttf', 430, (232, 230, 216), (44, 64, 56), seed=5); bos = Image.open('out/tex/tahta_bos.png'); ft = ImageFont.truetype(F + 'CabinSketch-Bold.ttf', 430); ds = [ImageDraw.Draw(bos).textlength(q, ft) + 8.6 for q in '1932']; xs = [(1200 - sum(ds)) / 2 + sum(ds[:i]) for i in range(5)]; yaz = []
    for k in range(8):
        o_ = bos.copy(); i = k // 2; x0, x1 = int(xs[i]) - 6 * (i > 0), int(xs[i + 1]) - 6; o_.paste(im.crop((0, 0, x0, 700)), (0, 0)) if k > 1 else None
        if k % 2: o_.paste(im.crop((x0, 0, x1, 345)), (x0, 0))
        o_.save(f'out/tex/tahta{k}.png'); yaz.append(put(card(f'tahta{k}', f'out/tex/tahta{k}.png', 2.5, 1.46, .04, 6, wob=.004), (0, 2.2, 2.05), (0, 1.2, 0)))
    teb = put(mesh('tebesir', cap((0, 0, 0), (.10, -.10, .16), .030), (-.05, -.15, -.05), (.16, .05, .21), .009, M.flat('#f2efe4', .9, name='teb'), lumps=.004), (0, 2.1, 2.7))
    for i, (x, z, a, b) in enumerate(((0, -.02, 1.36, .055), (0, 1.48, 1.36, .055), (-1.27, .73, .055, .80), (1.27, .73, .055, .80))): put(mesh(f'cerceve{i}', box((x, -.01, z), (a, .05, b), .02), (x - a - .1, -.1, z - b - .1), (x + a + .1, .1, z + b + .1), .022, M.clay('#8a5a33')), parent=t)
    d = Human('dr'); d.root.location = (0, 1.15, -.10); d.root.scale = (1.06,) * 3
    cs = [Cat(f'c{i}', p, c, thin=th, vox=.032, hvox=.021) for i, (p, c, th) in enumerate(((RAW, TABBY, 0), (lerp(RAW, COOK, .2), GREY, .1), (lerp(RAW, COOK, .15), GINGER, .1), (lerp(RAW, COOK, .1), BW, .1)))]
    X0 = (-.66, -.23, .22, .66); X1 = (-.94, -.49, .49, .94); [setattr(c.root, 'scale', (.40,) * 3) for c in cs]
    ip = card('serit', None, .085, 1.0, .004, 5, mat=M.flat('#e9dcae', .6, name='bant2'), wob=.004); put(ip, (0, -2.6, .006), (-90, 0, 0))
    sa = sign('ciG', 'ÇİĞ', .86, .48, size=185, stick=False, fg=(120, 28, 24)); sb = sign('pismis', 'PİŞMİŞ', 1.08, .48, size=160, fg=(70, 38, 18))
    for q in (sa, sb): tube(q.name + '.sap', [(0, .11, -.55), (0, .11, 0), (0, .12, .3)], .024, M.flat('#c9a56b', .7, name='cop'), parent=q)
    pa = put(bowl('pa', '#5b7d5a', .40, .13), (-.70, -2.02, 0)); pb = put(bowl('pb', '#a3553c', .40, .13), (.70, -2.02, 0)); ea = put(steak('ea'), sc=.56); eb = put(steak('eb', True), sc=.56)
    st = [steam(f'bh{i}', .46, .042, i) for i in range(2)]; w.camera((0, -8.4, 1.75), (0, 0, 1.25), 50, 2.6); n = S('n2'); dk, yz = S('doktor'), S('yuzler'); sp = S('ayir'); c1, c2 = S('cig'), S('pismis')
    def poz(f):
        k = max(0, f - 1) // 2 if f < 17 else 8; t.hide_render = k < 8; [setattr(o_, 'hide_render', i != k) for i, o_ in enumerate(yaz)]; i = min(3, k // 2); a_ = f % 4
        vis(teb, f < 19); put(teb, ((xs[i] + ds[i] * (.35 + .25 * (a_ % 2))) / 1200 * 2.5 - 1.25, 2.13, 2.05 + (.95 - .17 * (a_ + .5)) if f < 17 else 2.2 - .5 * (f - 17)), (0, J(9, f, 9), 0))
        mk = ('a', 'e', 'o', 'duz', 'a', 'gul', 'e', 'duz')[(f // 2) % 8] if 3 < f < c1 - 4 or c1 <= f < c1 + 8 or c2 <= f < c2 + 8 else 'gul'; d.mouth(mk); d.take(f // 3); d.blink(f in (14, 15, 40, 41, 66, 67))
        d.head.rotation_euler = (rad(key(f, [(sp - 4, 0), (sp, 12), (c1 - 6, 10), (c1, 4)]) + J(1, f, .5)), rad(4 * math.sin(f * .3) + J(2, f, .5)), rad(key(f, [(0, -8), (10, 8), (sp, 0), (c1 - 3, 0), (c1 + 2, -20), (c2 - 3, -20), (c2 + 2, 20), (n, 0)]))); d.look(key(f, [(c1 - 3, 0), (c1, -1), (c2 - 3, -1), (c2, 1), (c2 + 12, 1), (c2 + 14, 0)]), key(f, [(sp - 4, 0), (sp, -1), (c2 + 12, -.6), (c2 + 14, 0)]))
        d.root.location.z = -.10 + .012 * math.sin(f * .5) - [2.9, 2.9, 2.1, 1.0, .1, -.12, .04, 0][min(7, max(0, f - dk + 1))]
        up = key(f, [(dk + 6, 0), (dk + 10, 1), (sp - 3, 1), (sp, .2)]); spread = key(f, [(sp - 1, 0), (sp + 6, 1), (c1 - 8, 1), (c1 - 4, 0)]); ra = key(f, [(c1 - 5, 0), (c1, 1)]); rb = key(f, [(c2 - 5, 0), (c2, 1)])
        for sg, r_, q in ((-1, ra, sa), (1, rb, sb)):
            h = np.array((sg * (.50 + .28 * spread + .32 * r_), -.42 - .25 * spread - .0 * r_, .12 + (.52 * up if sg == 1 else .1 * up) + .10 * spread + .32 * r_)) + [J(5 + sg, f, .006) for _ in range(3)]
            k = 'yumruk' if r_ > .15 else ('basparmak' if sg == 1 and up > .6 and spread < .1 else 'acik'); d.arm(sg, h, (0, 0, 0) if k != 'acik' else (-10, sg * 25, 0), k)
            vis(q, r_ > .15); wx = d.root.matrix_world if False else None; put(q, (h[0] * 1.06, 1.15 + h[1] * 1.06 - .13, -.10 + h[2] * 1.06 + .55 * .9), (0, sg * -5 + 6 * math.sin(f * .6) * (r_ > .9) * .5 + J(9, f, .6), 0), .95)
        for i, c in enumerate(cs):
            q = key(f, [(sp + i % 2, 0), (sp + 8 + i % 2, 1)]); hop = abs(math.sin(q * math.pi * 3)) * .10 * (0 < q < 1); c.root.location = (X0[i] + (X1[i] - X0[i]) * q, -1.15 - .12 * (i % 2), hop); c.root.rotation_euler[1] = rad(8 * math.sin(q * math.pi * 6) * (0 < q < 1))
            g = yz + (1, 3, 0, 4)[i] * 2; c.root.scale = (.40 * pop(f, g),) * 3; vis(c.root, f >= g); c.use(0); g = c1 if i < 2 else c2; c.side = -1 if i < 2 else 1; cat_life(c, f, i * 3, (sp - 3 + i, 60 + i * 7)); ld = key(f, [(g, 0), (g + 4, 1)])
            head_rot(c, -16 * (1 - ld) * (f > 4) + 13 * ld, 5 * math.sin(f * .2 + i), (12 if i < 2 else -12) * (1 - ld), f, 40 + i * 5); c.head.look(0, .8 - 1.7 * ld, .7); c.head.say(ld > .9 and (f + i) % 7 < 3)
        lp = key(f, [(sp - 2, .0001), (sp + 5, 1)]); ip.scale = (1, 1, 1.75 * lp); vis(ip, f > sp - 2); ip.location.y = -.6; put(ip, (0, -2.75, .006), (-90, 0, 0))
        for e, x, g in ((ea, -.70, c1), (eb, .70, c2)):
            z = [2.6, 1.9, 1.2, .62, .27, .33, .30][min(6, max(0, f - g + 2))]; put(e, (x, -2.10, z), (-24, (10 if x < 0 else -9) + J(4, f, .4), 0)); vis(e, f >= g - 2)
        for i, c in enumerate(st): g = key(f, [(c2 + 5 + 2 * i, 0), (c2 + 11 + 2 * i, 1)]); put(c, ((.52, .92)[i], -2.0, .50), (0, 0, 0), (.5 + .5 * g, 1, max(.001, g))); steam_pose(c, f + 3 * i, g > 0)
        q = key(f, [(0, 0), (n, 1)], True); cl = key(f, [(0, 1), (dk - 3, .93), (dk + 4, 0)]); w.shoot(f, (.18 - .36 * q, -8.3 + .95 * q + 3.4 * cl, 2.05 - .1 * q + .55 * cl), (0, 2.0 * cl, .82 + 1.92 * cl), (0, key(f, [(dk - 3, 2.1), (dk + 3, .7), (sp - 6, .7), (sp, -.6), (c1, -.8), (c1 + 8, -1.4)]), 1.4))
    return poz
# ---------------------------------------------------------------- 3/4: olcum
def ruler():
    def ex(im, d):
        W, H = im.size; f = ImageFont.truetype(F + 'PatrickHand-Regular.ttf', 74)
        for i in range(0, 41):
            x = 40 + i * (W - 80) / 40; h = 92 if i % 5 == 0 else (60 if i % 5 != 0 and i % 1 == 0 else 0); d.line([(x, 0), (x + J(i, 0, 1.5), h)], fill=(60, 34, 20), width=5)
            if i % 5 == 0: k = str(abs(i - 20)); d.text((x - d.textlength(k, f) / 2, 92), k, (60, 34, 20), f)
    text_tex('out/tex/cetvel.png', ' ', 1500, 190, 'PatrickHand-Regular.ttf', 10, (0, 0, 0), (222, 178, 92), extra=ex, seed=3); return card('cetvel', 'out/tex/cetvel.png', 1.95, .247, .03, 8, wob=.003)
def stickp(name, L=1.5):
    m = M.wood('#d9b981', '#b08a52', 1.6, 'z', name='dondurma') ; f = lambda p: -smin(-(ell((0, 0, 0), (9, 9, 9))(p) * 0 + np.maximum(np.linalg.norm(np.stack([p[..., 0], np.maximum(np.abs(p[..., 2]) - L / 2 + .07, 0)], -1), axis=-1) - .075, np.abs(p[..., 1]) - .016)), 9, .0); return mesh(name, f, (-.12, -.04, -L / 2 - .05), (.12, .04, L / 2 + .05), .0085, m, lumps=.002, boil=0, takes=1)
def s3():
    w = Set(seed=3).table(); w.back('fon_yesil'); c = Cat('a', RAW, TABBY, vox=.018, hvox=.0115); c.side = -1; r = put(ruler(), (0, -.86, 1.02), (-6, 0, 0)); sl, sr = stickp('sol'), stickp('sag')
    e = put(sign('ciG2', 'ÇİĞ ET', 1.35, .52, size=190, fg=(120, 28, 24)), (0, 2.2, 3.02), (0, -3, 0)); tape('bt', .42, .13, 5, (0, 2.10, 3.46)); w.camera((0, -6, 1.75), (0, 0, 1.55), 50, 2.0); n = S('n3'); m = S('dolgun')
    def poz(f):
        cat_life(c, f, 2, (7, 33)); tr = key(f, [(0, 62), (3, 62), (11, 0)]); c.root.rotation_euler[2] = rad(tr * .55); q = key(f, [(m - 8, 0), (m, 1)]); sq = [0, .05, .09, .05, .02, .035, .03][min(6, max(0, f - m + 1))]
        hp = key(f, [(m + 6, 0), (m + 9, 1)]); head_rot(c, 2 * math.sin(f * .3), key(f, [(m + 7, 0), (m + 11, 7), (m + 16, -7), (m + 21, 3)]), tr * .45, f, 60); c.head.root.scale = (1 - sq, 1 + sq * .4, 1 + sq * .7); c.head.look(key(f, [(8, .6), (12, 0), (m - 6, 0), (m - 4, .8), (m - 1, -.8), (m + 3, 0)]), 0, .55)
        c.head.blink(max(blinks(f, (7, 33)), .62 * hp)); c.head.say(m + 12 <= f <= m + 14)
        for s_, sg in ((sl, -1), (sr, 1)): put(s_, (sg * (key(f, [(m - 8, 1.5), (m, .735 - .03 * (f >= m))]) + J(4 + sg, f, .003)), -.12, 1.62), (0, sg * key(f, [(m - 8, 14), (m, 0)]) + J(sg + 8, f, .3), 0))
        r.location.z = key(f, [(m - 11, .2), (m - 5, 1.0)]) + J(7, f, .002); p = key(f, [(0, 0), (n, 1)], True); w.shoot(f, (.5 - .5 * p, -6.4 + .7 * p, 1.80), (0, 0, 1.27), (0, -.5, 1.65))
    return poz
def chalk_outline(head, sc=1.0):
    xs = np.linspace(-1, 1, 161, dtype=np.float32); zs = np.linspace(-.7, 1.1, 145, dtype=np.float32); ys = np.linspace(-.7, .5, 31, dtype=np.float32); P = np.stack(np.meshgrid(xs, zs, ys, indexing='ij'), -1)[..., [0, 2, 1]]
    from skimage.measure import find_contours
    D = head.f(P).min(-1); c = max(find_contours(D, 0.0), key=len)[::5]; return [(np.interp(a, range(161), xs) * sc, 0, np.interp(b, range(145), zs) * sc) for a, b in c]
def s4():
    w = Set(seed=4).table(); w.back('fon_pas'); H = [RAW, lerp(RAW, COOK, .4), lerp(RAW, COOK, .72), lerp(RAW, COOK, 1), COOK]
    H = [dict(h) for h in H]; [h.update(scale=s_) for h, s_ in zip(H, (1, .985, .97, .95, .80))]; H[1].update(H=.47, flat=.10); H[2].update(H=.44, flat=.16)
    c = Cat('b', dict(COOK, scale=1.), GINGER, thin=.35, vox=.018, hvox=.0125, heads=H); r = put(ruler(), (0, -.86, 1.02), (-6, 0, 0)); sl, sr, pr = stickp('sol'), stickp('sag'), stickp('ust', 1.7)
    pts = chalk_outline(c.heads[0], 1.06); ch = tube('tebesir', pts + [pts[0]], .014, M.flat('#f2ead8', .95, name='tebesir'), smooth=False, res=2); ch.location = (0, .46, 1.68); ch2 = [i for i in range(0)]
    e = put(sign('nesil2', '2. NESİL', 1.5, .52, size=186, fg=(70, 38, 18)), (0, 2.2, 3.02), (0, 3, 0)); bt = tape('bt', .42, .13, -5, (0, 2.10, 3.46)); w.camera((0, -6, 1.75), (0, 0, 1.55), 50, 2.0); n = S('n4'); y, k = S('yassi'), S('kucul'); hit = (y, y + 6, y + 12); g = S('ikinci')
    def poz(f):
        i = 0 if f < hit[0] else 1 if f < hit[1] else 2 if f < hit[2] else 3 if f < k else 4; c.use(i); cat_life(c, f, 4, (5, 22), tail=.5); near = min((abs(f - h) for h in hit)); press = f >= y - 6 and f < hit[2] + 3
        zt = [2.14, 2.02, 1.93, 1.90][min(i, 3)]; pz = key(f, [(y - 9, 4.2), (y - 3, zt + .32)]) if f < y else zt + (.0 if near == 0 else .06 if near == 1 else .24 if near == 2 else .30); pz = key(f, [(hit[2] + 2, pz), (hit[2] + 7, 4.3)]) if f > hit[2] + 2 else pz; put(pr, (.12 + J(3, f, .004), -.12, pz), (90, 0, 0)); pr.rotation_euler = (0, pi2 + rad(J(2, f, .6) + 3), 0); pr.scale = (1.4, 3.2, 1)
        sq = .10 if near == 0 and press else .03 if near == 1 and press else 0; kk = [1.0, .93, 1.06, .98, 1.0][min(4, max(0, f - k))] if f >= k else 1; b0 = c.head.P['scale']; c.head.root.scale = (b0 * kk * (1 + sq * .5), b0 * kk, b0 * kk * (1 - sq))
        c.head.blink(1. if near <= 1 and press else max(blinks(f, (5, 22)), .18 if f > k else 0)); c.head.look(key(f, [(g, 0), (g + 3, 0), (y - 6, 0), (hit[2] + 4, 0), (k + 7, -.9), (k + 12, .9), (k + 17, 0)]), key(f, [(y - 8, 0), (y - 4, 1), (hit[2], 1), (hit[2] + 4, -.1)]), key(f, [(y - 8, .5), (y - 3, 1.0), (k + 8, .8)]))
        head_rot(c, -3 * (press and near > 1), key(f, [(k + 4, 0), (k + 9, -6), (k + 15, 0)]), key(f, [(0, -16), (8, 0)]), f, 70); wd = [.735, .64, .56, .52, .435][i]; pv = [.735, .735, .64, .56, .52][i]; since = f - ([0] + list(hit) + [k])[i]
        for s_, sg in ((sl, -1), (sr, 1)): put(s_, (sg * ((pv + (wd - pv) * min(1, max(0, since) / 3) if i else .735) + key(f, [(0, .5), (6, 0)]) + J(4 + sg, f, .003)), -.12, 1.62), (0, J(sg + 8, f, .3), 0))
        vis(ch, f > 5); e.scale = (pop(f, g),) * 3; vis(e, f >= g); vis(bt, f >= g + 3); p = key(f, [(0, 0), (n, 1)], True); w.shoot(f, (-.25 + .4 * p, -6.3 + .75 * p, 1.80), (0, 0, 1.27), (0, -.45, 1.65))
    return poz
# ---------------------------------------------------------------- 5: raf / nesiller
def s5():
    w = Set(seed=5, k=1.0); RH = 1.72; mt = M.tex('raf', .55, .02, strength=.5); L = w.L
    put(card('arka', None, 6, 12, .03, 3, mat=M.tex('fon_mavi', .85, .03)), (0, .95, -7.6))
    def tahta(n, c, h): 
        me = bpy.data.meshes.new(n); x, y, z = h; vs = [(sx * x, sy * y, sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]; fs = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]; me.from_pydata(vs, [], fs); uv = me.uv_layers.new(); ln = z > x; off = random.Random(n).random()
        for p in me.polygons:
            for li in p.loop_indices: v = me.vertices[me.loops[li].vertex_index].co; a, b = (v.z, v.x + v.y) if ln else (v.x, v.y + v.z); uv.data[li].uv = (a * .22 + off, b * .22 + off * 3)
        me.materials.append(mt); o = link(bpy.data.objects.new(n, me)); o.location = c; m = o.modifiers.new('b', 'BEVEL'); m.width = .012; m.segments = 2; return o
    for i in range(5): tahta(f'raf{i}', (0, .15, -i * RH - .05 + (RH if i == 9 else 0)), (1.42, .72, .05))
    tahta('ust', (0, .15, RH - .02), (1.42, .72, .05)); 
    for sg in (-1, 0, 1): tahta(f'dik{sg}', (sg * 1.40, .16 + .02 * (sg == 0), -1.5 * RH - .05), (.045 if sg else .035, .72 - .02 * (sg == 0), 2.5 * RH))
    sa = put(sign('ciG3', 'ÇİĞ', .62, .30, size=112, fg=(120, 28, 24)), (-.70, -.60, 1.38), (0, 3, 0)); sb = put(sign('pismis3', 'PİŞMİŞ', .84, .30, size=102, fg=(70, 38, 18)), (.70, -.60, 1.38), (0, -2, 0)); cats = []
    def kit(n, P, C, x, row, sc, side=1, thin=0, y=0, big=1.0):
        P = dict(P); P['scale'] *= big; c = Cat(n, P, C, thin=thin, vox=.034, hvox=.022, takes=3); c.root.scale = (sc,) * 3; c.root.location = (x, y, -row * RH); c.side = side; c.row = row; c.x = x; c.sg = 1 if x > 0 else -1; cats.append(c); return c
    r1 = lerp(RAW, COOK, .1); kit('r0', RAW, TABBY, -.72, 0, .46); kit('p0', lerp(RAW, COOK, .25), GINGER, .72, 0, .46, 1, .1)
    kit('r1a', RAW, TABBY, -.98, 1, .36, -1); kit('r1b', r1, GREY, -.44, 1, .36, 1); kit('p1a', COOK, GINGER, .46, 1, .37, -1, .6); kit('p1b', COOK, BW, .98, 1, .37, 1, .6)
    kit('r2a', RAW, TABBY, -1.05, 2, .29, -1, 0, -.1, 1.12); kit('r2b', r1, BW, -.70, 2, .29, 1, 0, .22, 1.12); kit('r2c', RAW, GINGER, -.36, 2, .29, 1, 0, -.1, 1.12); weak = kit('p2', dict(COOK, scale=.72), GINGER, .72, 2, .30, 1, 1., -.05, 1.0)
    kit('r3a', RAW, TABBY, -1.08, 3, .27, -1, 0, -.15, 1.15); kit('r3b', RAW, GREY, -.72, 3, .27, 1, 0, -.02, 1.15); kit('r3c', r1, GINGER, -.35, 3, .27, 1, 0, -.15, 1.15); kit('r3d', r1, BW, -.90, 3, .27, 1, 0, .42, 1.15)
    lab = [put(sign(f'n{i}', f'{i + 1}. NESİL', .74, .24, size=84, fg=(50, 34, 24), bg=(232, 220, 190), seed=20 + i), (0, -.60, -i * RH - .17), (4, (-3, 2, -2, 3)[i], 0)) for i in range(4)]
    toz = put(cotton('toztopu', .10, 6), (1.25, -.3, -3 * RH + .12)); web = M.flat('#d8d6d0', .8, name='ag'); W = []
    for i, a in enumerate(np.linspace(0, 90, 5)): W.append(tube(f'ag{i}', [(0, 0, 0), (-.25 * math.cos(rad(a)), 0, -.25 * math.sin(rad(a))), (-.5 * math.cos(rad(a)), 0, -.5 * math.sin(rad(a)))], .004, web, res=1))
    for j in (1, 2, 3, 4): W.append(tube(f'agh{j}', [(-.115 * j * math.cos(rad(a)) * (1 if q % 2 == 0 else .88), 0, -.115 * j * math.sin(rad(a)) * (1 if q % 2 == 0 else .88)) for q, a in enumerate(np.linspace(0, 90, 9))], .0032, web, res=1))
    for o in W: o.location = (1.35, -.35, -2 * RH - .10)
    w.L.append(area('on', (-.9, -6.2, 2.4), (0, 0, .5), 1.1, 200, (1, .84, .62))); w.E.append(200); w.camera((0, -6.6, .9), (0, 0, .6), 50, 2.4); n = S('n5'); u, z4 = S('ucuncu'), S('dorduncu'); hd = S('dogmadi')
    def poz(f):
        zc = key(f, [(0, .72), (3, .66), (u - 3, -RH + .68), (u, -RH + .64), (u + 9, -2 * RH + .72), (z4 - 3, -2 * RH + .62), (z4 + 9, -3 * RH + .80), (n, -3 * RH + .70)])
        for i, c in enumerate(cats):
            if abs(-c.row * RH + .5 - zc) > 2.6: vis(c.root, False); continue
            vis(c.root, True); c.use(0); cook = c.sg > 0; cat_life(c, f, i * 5, (4 + (i * 7) % 11, 27 + (i * 5) % 13, 55 + (i * 3) % 9), tail=.3 if cook else 1.1); hop = abs(math.sin(f * .5 + i * 1.7)) * .05 * (not cook and c.row > 1); c.root.location.z = -c.row * RH + hop
            toz_l = key(f, [(hd, 0), (hd + 4, 1)]) if c.row == 3 else 0; head_rot(c, 7 * cook + 2 * math.sin(f * .3 + i), (5 if cook else 8) * math.sin(f * (.12 if cook else .28) + i * 2), 26 * toz_l + J(3, f // 6 + i, 5), f, 80 + i * 4); c.head.look(.9 * toz_l, -.35 * cook, .75); c.head.blink(max(c.head_b if hasattr(c, 'head_b') else 0, blinks(f, (4 + (i * 7) % 11, 27 + (i * 5) % 13, 55 + (i * 3) % 9)), .28 if cook and c.row == 1 else 0)); c.head.say(not cook and c.row > 1 and (f + i * 3) % 12 < 3 and toz_l < .5)
        dr = key(f, [(u + 6, .35), (u + 14, .6), (z4 - 4, 1.)]); weak.head.blink(max(dr * .95, .35)); head_rot(weak, key(f, [(u, 6), (z4 - 4, 20)]), key(f, [(u, 0), (z4 - 4, 9)]), 0, f, 99); weak.root.rotation_euler[1] = rad(key(f, [(u + 4, 0), (z4 - 3, 4)]))
        tx = key(f, [(z4 + 2, 1.22), (n - 2, .30)], True); put(toz, (tx, -.35, -3 * RH + .115 + abs(math.sin(f * .45)) * .02), (0, (1.22 - tx) * -560, 0)); 
        for i, l in enumerate(L): l.location.z = (5.2, 2.4, 4.4, 1.5)[i] + zc - .9
        w.shoot(f, (.0 + .12 * math.sin(f * .05), -6.75, zc + .28), (0, 0, zc), (0, -.35, zc))
    return poz
# ---------------------------------------------------------------- 6: tacli biftek
def s6():
    w = Set(seed=6).table(); w.back('fon_mavi'); 
    kd = put(mesh('kaide', union(cyl((0, 0, .12), .62, .12, .03), cyl((0, 0, .34), .48, .12, .03), k=.02), (-.7, -.7, -.03), (.7, .7, .55), .018, M.clay('#d8cdb8'), lumps=.012), (0, 0, 0)); e = put(steak('e'), sc=1.22)
    gz = M.clay('#e2b33a', rough=.35); cr = empty('tac'); zig = lambda p: inter(inter(sub(cyl((0, 0, .13), .27, .16, .01), cyl((0, 0, .13), .235, .3, .01)), lambda q: q[..., 2] - (.13 + .13 * np.abs(((np.arctan2(q[..., 1], q[..., 0]) / 6.2832 * 6) % 1) * 2 - 1))), lambda q: -q[..., 2])(p); put(mesh('tac.g', zig, (-.35, -.35, -.05), (.35, .35, .34), .010, gz, lumps=.006, boil=.002), parent=cr)
    [put(mesh(f'tac.m{i}', ell((0, 0, 0), .035), (-.05,) * 3, (.05,) * 3, .007, M.clay(c, wet=.6), lumps=0, boil=0, takes=1), (.265 * math.cos(a), .265 * math.sin(a), .06), parent=cr) for i, (a, c) in enumerate(((-pi2 - .75, '#3f79a8'), (-pi2, '#b3262b'), (-pi2 + .75, '#4f8a4a')))]
    isin = empty('isin', (0, 1.6, 1.55)); 
    for i in range(14):
        a = i / 14 * 6.2832; me = bpy.data.meshes.new('is'); r0, r1, d = .55, (1.75 if i % 2 else 1.45), .115; me.from_pydata([(r0 * math.cos(a - d * .5), 0, r0 * math.sin(a - d * .5)), (r1 * math.cos(a - d), 0, r1 * math.sin(a - d)), (r1 * math.cos(a + d), 0, r1 * math.sin(a + d)), (r0 * math.cos(a + d * .5), 0, r0 * math.sin(a + d * .5))], [], [(0, 1, 2, 3)]); me.materials.append(M.flat('#e8bf52' if i % 2 else '#d9853a', .75, name='kagitisin')); o = link(bpy.data.objects.new('is', me)); o.parent = isin; o.location.y = .01 * (i % 2); m = o.modifiers.new('s', 'SOLIDIFY'); m.thickness = .015
    w.camera((0, -6.6, 1.5), (0, 0, 1.3), 50, 2.2); n = S('n6'); h = S('hayir')
    def poz(f):
        for q in (kd, *e.children, *cr.children): set_take(q, f // 3)
        fall = f - h; t = max(0, fall); sag = [0, -.03, .04, .10, .13, .12, .13][min(6, t)]; put(e, (0 + J(1, f, .003), 0, .92 - sag * .5 + (0 if t else .03 * abs(math.sin(f * .4)))), (0, (4 * math.sin(f * .35) if not t else key(t, [(0, 0), (4, 16), (7, 12)])), 0), (1.22 * (1 + sag * .35), 1.22, 1.22 * (1 - sag * .7)))
        P = [(-.12, .05, 1.36, -8), (-.12, .0, 1.40, -4), (.08, -.1, 1.50, 14), (.36, -.25, 1.40, 48), (.54, -.50, 1.02, 85), (.62, -.66, .50, 120), (.66, -.76, .26, 150), (.69, -.80, .34, 172), (.70, -.82, .27, 180)]; p = P[min(8, t)]; put(cr, (p[0] + J(2, f, .003), p[1], p[2] + (0 if t else .03 * abs(math.sin(f * .4)))), (key(t, [(0, 8), (8, 0)]), p[3] + (4 * math.sin(f * .35) if not t else 0), 20))
        isin.rotation_euler[1] = rad(f * 2.2 if not t else h * 2.2); dz = [0, 0, .1, .5, 1.2, 2.2, 3.2][min(6, max(0, t - 3))]; isin.location.z = 1.42 - dz; isin.scale = (pop(f, -3),) * 3; vis(isin, t < 9)
        w.L[0].data.energy; k = key(f, [(h + 1, 1), (h + 5, .62)]); w.E[:] = [420 * k, 80 * k, 240 * k]; q = key(f, [(0, 0), (n, 1)], True); w.shoot(f, (.1, -6.9 + .6 * q, 1.75), (0, 0, .85), (0, -.15, 1.0))
    return poz
# ---------------------------------------------------------------- 7: tencere + kedi
def s7():
    w = Set(seed=7).table(); w.back('fon_krem'); X = -.62; tp = put(pot('tencere'), (X, .15, .46), sc=.92); fl = [[put(flame(f'f{i}{j}', .30, i * 3 + j), (X - .36 + i * .24, -.12 + .1 * (i % 2), .02)) for i in range(4)] for j in range(2)]
    for i, (x, y) in enumerate(((-.42, -.28), (.42, -.28), (-.42, .5), (.42, .5))): put(mesh(f'ayak{i}', box((0, 0, .23), (.05, .05, .23), .02), (-.1, -.1, -.05), (.1, .1, .5), .014, M.clay('#4a4643')), (X + x, y, 0))
    e = put(steak('e'), sc=.62); e2 = put(steak('e2', True), sc=.62); c = Cat('b', COOK, GINGER, thin=.55); c.root.location = (.80, -.1, 0); c.root.scale = (.72,) * 3; c.side = 1; B = [ball(f't{i}', .125) for i in range(6)]; hero = ball('hero', .26); lb = sign('taurin', 'TAURİN', .92, .33, size=122, fg=(120, 70, 10), bg=(240, 226, 190)); st = [steam(f'bh{i}', 1.15, .10, i) for i in range(2)]; pf = cotton('pif', .13, 9); ih = string('ih')
    w.camera((0, -7.6, 1.7), (0, 0, 1.25), 50, 2.4); n = S('n7'); t0, az, kd = 6, S('azal'), S('kedi')
    def poz(f):
        for j in range(2): [vis(q, (f // 2) % 2 == j) for q in fl[j]]; [put(q, sc=1 + J(i, f // 2, .10)) for i, q in enumerate(fl[j])]
        [set_take(o, f // 2) for o in tp.children]; dip = key(f, [(0, 0), (4, 0), (9, 1)]); ck = f >= az + 6; vis(e, not ck); vis(e2, ck); q = e2 if ck else e; put(q, (X + .02, .10, key(f, [(0, 1.95), (3, 1.75), (8, 1.16)]) + (.035 * math.sin(f * .8) if f > 8 else 0)), (-6, 12 + 6 * math.sin(f * .55), 0))
        # bas rol: taurin topu
        hz = [3.4, 2.9, 2.45, 2.25, 2.38, 2.32][min(5, max(0, f - t0 + 2))]; out = key(f, [(az + 5, 0), (az + 12, 1)]); put(hero, (.28 + out * 2.2, -.5, hz + .02 * math.sin(f * .5) + out * .6), (0, 10 * math.sin(f * .4) + out * 90, 0)); vis(hero, f >= t0 - 2 and out < 1); [set_take(o, f // 3) for o in hero.children]; put(lb, (.28 + out * 2.2, -.56, hz - .66 + out * .6), (0, 5 * math.sin(f * .4 - .6), 0)); vis(lb, f >= t0 - 1 and out < 1); set_tube(ih, [(.28 + out * 2.2, -.45, hz + .2), (.28 + out * 2.2, -.45, hz + 1.), (.28 + out * 2.2, -.45, hz + 2.2)], .006); vis(ih, f >= t0 - 2 and out < 1)
        for i, b in enumerate(B):
            g = az + 1 + i * 4; t = (f - g) / 15; on = 0 <= t < 1; vis(b, on)
            if on: sx = (-.35, .25, -.05, .45, -.2, .35)[i]; put(b, (X + .1 * sx + sx * 1.5 * t, -.15 - .5 * t, 1.08 + 2.5 * t - .55 * t * t), (0, 200 * t * (1 if i % 2 else -1), 0), min(1, .5 + t * 4) * (1 - .55 * max(0, t - .6) / .4))
        for i, s_ in enumerate(st): put(s_, (X + (-.24, .26)[i], .35, (1.08, 1.0)[i]), (0, 0, 0), 1); steam_pose(s_, f + 3 * i)
        cat_life(c, f, 3, (4, 30, 58)); lk = key(f, [(t0 - 3, 0), (t0, 1), (kd - 3, 1), (kd, 0)]); head_rot(c, -10 * lk, key(f, [(kd + 14, 0), (kd + 18, 8)]), -20 * lk * key(f, [(az - 1, .2), (az + 4, 1)]), f, 90); c.head.look(-.7 * lk, .75 * lk, .9 if lk > .5 else .6)
        a, b_ = kd + 3, kd + 14; sn = a <= f < b_; tr = J(5, f, .012) if sn else 0; pu = key(f, [(a, 0), (b_ - 1, 1)]) * (f < b_); c.root.location = (.80 + tr, -.1, 0); c.root.scale = (.72 * (1 + .10 * pu), .72, .72 * (1 - .07 * pu)); 
        if sn: c.head.blink(.95); c.head.root.scale = (.84 * (1 + .08 * pu),) * 3
        else: c.head.root.scale = (.84,) * 3; (f >= b_) and c.head.blink(max(.30, blinks(f, (b_ + 8,))))
        if f >= b_ + 2: c.head.look(0, -.75, .95); head_rot(c, 10, 8, 0, f, 90)
        t = (f - b_) / 9; vis(pf, 0 <= t < 1); (0 <= t < 1) and put(pf, (1.22 + .22 * t, -.45, .45 + .35 * t), (0, f * 20, 0), max(.001, math.sin(math.pi * min(1, t + .15))))
        q = key(f, [(0, 0), (n, 1)], True); px = key(f, [(kd - 2, 0), (kd + 8, 1)]); w.shoot(f, (.0 + .55 * px, -8.0 + .5 * q + 1.7 * px, 1.8 - .25 * px), (.0 + .58 * px, 0, 1.00 - .22 * px), (.3, -.5, 1.4))
    return poz
# ---------------------------------------------------------------- 8: sen
def s8():
    w = Set(seed=8); plane('masa', 9, 6.5, M.tex('masa', .5, .02), (0, -2.75, 0)); put(mesh('kenar', box((0, .5, -.12), (4.5, .05, .12), .03), (-2, .4, -.3), (2, .6, .05), .03, M.flat('#5a3319', .5))); w.back('fon_yesil'); d = Human('sen', skin='#e0ab84', coat='#d9a02e', hair='#4a2d1c', kind='cocuk'); d.root.location = (-.18, 1.0, -.05); d.root.scale = (1.12,) * 3
    pl = put(bowl('tabak', '#4f7fa0', .56, .10), (-.30, -.95, 0)); e = put(steak('e', True), (-.30, -1.0, .33), (-30, 6, 0), .80); st = [steam(f'bh{i}', .56, .055, i) for i in range(2)]; c = Cat('b', COOK, GINGER, thin=.5); c.root.location = (.98, -.75, 0); c.root.scale = (.60,) * 3; c.side = 1; B = [ball(f't{i}', .135) for i in range(7)]
    w.camera((0, -8, 1.8), (0, 0, 1.3), 50, 2.4); n = S('n8'); u, p, end = S('uret'), S('pisir'), S('son'); A = [(-1.18 + i * .36, 2.75 - .30 * ((i - 3) / 3) ** 2 * 1.6) for i in range(7)]; gr = end + 3
    def poz(f):
        d.take(f // 3); d.root.location.z = -.05 + .014 * math.sin(f * .5); tap = u - 6 <= f < u + 16; tb = (f - u) % 6 if tap else 9; bx = .05 if tb == 0 else 0
        d.mouth('duz' if f < u - 3 else 'a' if f < u + 9 else 'o' if gr <= f < gr + 9 else 'gul'); d.blink(f in (6, 7, p - 5, p - 4, gr + 14, gr + 15)); d.brow and [setattr(b.location, 'z', .60 + .035 * (u - 3 <= f < u + 12) + .03 * (gr <= f < gr + 10)) for b in d.brow]
        th = key(f, [(p - 3, 0), (p + 2, 1)]); wob = .02 * math.sin(f * .9) * (th > .9)
        ha = (.13, -.50 - (0 if tb == 0 else .10 if tb in (1, 5) else .16), .38); hb = (.62 - .06 * th, -.42 - .12 * th, .15 + .55 * th + wob); d.arm(1, tuple(np.array(hb) * (1, 1, 1)), (0, 8 * th, 0), 'basparmak' if th > .4 else 'acik'); d.hands[1]['basparmak'].scale = (1.3,) * 3
        lt = key(f, [(u - 9, 0), (u - 5, 1), (u + 15, 1), (u + 19, 0)]); d.arm(-1, tuple(np.array((-.62, -.42, .12)) * (1 - lt) + np.array((-ha[0], ha[1], ha[2])) * lt), (0, 35 * lt, 0), 'acik')
        d.head.rotation_euler = (rad(key(f, [(u - 6, 0), (u, 9), (u + 5, 9), (u + 10, -8), (p - 4, -6), (p, 2)]) + J(1, f, .4)), rad(5 * math.sin(f * .25) + J(2, f, .4)), rad(key(f, [(gr, 0), (gr + 5, 24), (n, 24)]))); d.look(key(f, [(u + 4, 0), (u + 10, -.8), (p - 6, .8), (p - 2, 0), (gr, 0), (gr + 3, 1)]), key(f, [(u - 6, 0), (u - 2, -.8), (u + 5, -.8), (u + 9, .9), (p - 5, .9), (p - 1, 0), (gr, 0), (gr + 3, -.5)]))
        d.root.scale = (1.12 * (1 + bx), 1.12, 1.12 * (1 - bx * .5)); me_ = (1.03, -1.12, 1.18)
        for i, b in enumerate(B):
            g = u + 1 + [3, 2, 4, 1, 5, 0, 6][i] * 2; t = min(1, max(0, (f - g) / 7)); vis(b, f >= g); x, z = A[i]; k = 1 - (1 - t) ** 2; pos = np.array((-.18 + (x + .18) * k, -.05 - .25 * k, .80 + (z - .80) * k + .35 * math.sin(math.pi * t) + .035 * math.sin(f * .4 + i))); sc = max(.05, min(1.1, t * 2.2)) if t < 1 else 1
            if i == 6:   # kedinin kaptigi top
                q = key(f, [(gr, 0), (gr + 8, 1)]); pos = pos * (1 - q) + np.array(me_) * q; sc = sc * (1 - .45 * q); vis(b, g <= f < gr + 9)
            put(b, tuple(pos), (0, (1 - t) * 300 + 8 * math.sin(f * .3 + i), 0), sc); [set_take(o, f // 3 + i) for o in b.children]
        cat_life(c, f, 6, (10, 38)); up = key(f, [(u + 8, 0), (u + 13, 1), (gr + 7, 1), (gr + 10, 0)]); head_rot(c, -20 * up, 0, -14 * up, f, 95); c.head.look(-.4 * up, .9 * up, .55 + .4 * up); c.head.say(gr + 2 <= f < gr + 9); hp = f - gr - 9
        if hp >= 0: k = [.12, -.06, .05, 0, 0][min(4, hp)]; c.head.root.scale = (.84 * (1 + k), .84, .84 * (1 - k)); c.head.blink(1. if hp > 3 else .6); head_rot(c, 0, 9 * math.sin(hp * .5), 0, f, 95); c.root.location.z = .05 * abs(math.sin(hp * .55))
        else: c.head.root.scale = (.84,) * 3; c.root.location.z = 0
        for i, s_ in enumerate(st): put(s_, ((-.56, -.08)[i], -.92, .70), (0, 0, 0), 1); steam_pose(s_, f + 3 * i)
        q = key(f, [(0, 0), (n, 1)], True); px = key(f, [(end, 0), (end + 9, 1)]); w.shoot(f, (.1 + .35 * px, -8.5 + .5 * q + 1.1 * px, 1.95), (0 + .33 * px, 0, 1.08 - .16 * px), (.1, -.5, 1.4))
    return poz
ALL = dict(s1=s1, s2=s2, s3=s3, s4=s4, s5=s5, s6=s6, s7=s7, s8=s8)
if __name__ == '__main__':
    import time
    nm, pct, spp, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; n = S('n' + nm[1]); fr = range(n) if len(sys.argv) < 6 or sys.argv[5] == 'hepsi' else [int(x) for x in sys.argv[5].split(',')] if ',' in sys.argv[5] or sys.argv[5].isdigit() else range(0, n, int(sys.argv[5][1:]))
    t = time.time(); poz = ALL[nm](); s = bpy.context.scene; s.cycles.samples = spp; s.cycles.adaptive_min_samples = min(8, spp); print('>> kuruldu', nm, round(time.time() - t, 1), flush=True); os.makedirs(f'{out}/{nm}', exist_ok=True)
    for f in fr:
        p = f'{out}/{nm}/{f:04d}.png'
        if os.path.exists(p) and os.path.getsize(p) > 1000: continue
        t = time.time(); s.cycles.seed = f; poz(f); render(os.path.abspath(p), pct); print('>>', nm, f, round(time.time() - t, 1), flush=True)
