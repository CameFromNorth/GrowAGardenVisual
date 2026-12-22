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
# ---------------------------------------------------------------- 6: sut deneyi
MILK = ('#f6f1e4', '#f1ead8', '#ecdfbd', '#e6cf93'); SUT = ('ÇİĞ', 'PASTÖRİZE', 'KONSERVE', 'ŞEKERLİ')
def milk(name, r, z, col, parent): return put(mesh(name + '.sut', cyl((0, 0, z), r, .022, .015), (-r - .06, -r - .06, z - .06), (r + .06, r + .06, z + .06), .013, M.clay(col, wet=.9, rough=.25), lumps=.008, boil=.004), parent=parent)
def etiket(i, w=.60, h=.19, size=64): return sign(f'sut{i}', SUT[i], w, h, size=size, fg=(120, 28, 24) if i == 0 else (50, 34, 24), bg=(232, 220, 190), seed=40 + i)
def sise(name):
    e = empty(name); g = union(cyl((0, 0, .24), .15, .24, .05), cap((0, 0, .46), (0, 0, .66), .13, .075), cyl((0, 0, .70), .085, .05, .02), k=.05)
    put(mesh(name + '.g', g, (-.22, -.22, -.03), (.22, .22, .80), .012, M.clay('#f4efe2', wet=.6, rough=.35), lumps=.008, boil=.003), parent=e); put(mesh(name + '.k', cyl((0, 0, .765), .098, .035, .015), (-.14, -.14, .70), (.14, .14, .84), .010, M.clay('#4f7fa0'), lumps=.004, boil=.002), parent=e)
    put(mesh(name + '.b', sub(cyl((0, 0, .25), .158, .075, .01), cyl((0, 0, .25), .12, .2, .01)), (-.2, -.2, .14), (.2, .2, .36), .010, M.clay('#4f7fa0'), lumps=.003, boil=.002), parent=e); return e
def s6():
    w = Set(seed=6); plane('masa', 9, 6.5, M.tex('masa', .5, .02), (0, -2.75, 0)); put(mesh('kenar', box((0, .5, -.12), (4.5, .05, .12), .03), (-2, .4, -.3), (2, .6, .05), .03, M.flat('#5a3319', .5))); w.back('fon_krem')
    text_tex('out/tex/tahta_sut.png', 'SÜT', 1200, 700, 'CabinSketch-Bold.ttf', 430, (232, 230, 216), (44, 64, 56), seed=6); t = put(card('tahtas', 'out/tex/tahta_sut.png', 2.5, 1.46, .04, 6, wob=.004), (0, 2.2, 1.93), (0, -1, 0))
    for i, (x, z, a, b) in enumerate(((0, -.02, 1.36, .055), (0, 1.48, 1.36, .055), (-1.27, .73, .055, .80), (1.27, .73, .055, .80))): put(mesh(f'cerceve{i}', box((x, -.01, z), (a, .05, b), .02), (x - a - .1, -.1, z - b - .1), (x + a + .1, .1, z + b + .1), .022, M.clay('#8a5a33')), parent=t)
    d = Human('dr'); d.root.scale = (1.06,) * 3; X = (-.84, -.28, .28, .84); r1 = lerp(RAW, COOK, .1)
    cs = [Cat(f'c{i}', p, c, thin=.05, vox=.032, hvox=.021) for i, (p, c) in enumerate(((RAW, TABBY), (r1, GREY), (r1, GINGER), (r1, BW)))]
    bs = [put(bowl(f'k{i}', c, .245, .12), (X[i], -1.95, 0)) for i, c in enumerate(('#5b7d5a', '#4f7fa0', '#c08a3a', '#a3553c'))]; ms = [milk(f'k{i}', .185, .098, MILK[i], bs[i]) for i in range(4)]; lb = [etiket(i, .52, .175, 55) for i in range(4)]; ss = sise('sise')
    w.camera((0, -8.4, 1.75), (0, 0, 1.25), 50, 2.6); n, su, gr, ka = S('n6'), S('sut'), S('grup'), S('kase')
    def poz(f):
        d.take(f // 3); d.mouth(('a', 'e', 'o', 'duz', 'a', 'gul', 'e', 'duz')[(f // 2) % 8] if 2 < f < n - 9 else 'gul'); d.blink(f in (9, 10, 36, 37, n - 6)); d.root.location = (0, 1.15, -.10 + .012 * math.sin(f * .5))
        d.head.rotation_euler = (rad(key(f, [(gr - 4, 0), (gr, 11)]) + J(1, f, .5)), rad(4 * math.sin(f * .3) + J(2, f, .5)), rad(key(f, [(0, 0), (su, -8), (ka - 2, -12), (ka + 14, 14), (n, 0)]))); d.look(key(f, [(ka - 2, -.6), (ka + 14, .7), (n - 8, 0)]), key(f, [(su - 4, 0), (su, -.7), (n - 10, -.7), (n - 6, 0)]))
        up = key(f, [(su - 5, 0), (su, 1), (gr, .9), (gr + 5, 0)]); [d.arm(sg, (sg * (.62 - .10 * up), -.36 - .16 * up, .10 + .34 * up), (-10, sg * 25, 0), 'acik') for sg in (1, -1)]
        for i, c in enumerate(cs):
            g = gr + (0, 2, 1, 3)[i] * 2; vis(c.root, f >= g); 
            if f < g: continue
            c.use(0); c.root.scale = (.37 * pop(f, g),) * 3; c.root.location = (X[i], -1.15, 0); c.side = -1 if i < 2 else 1; cat_life(c, f, i * 3, (g + 9, g + 26 + i)); fo = key(f, [(ka + 4 * i, 0), (ka + 4 * i + 3, 1)]); head_rot(c, 10 * fo, 5 * math.sin(f * .28 + i * 2), 0, f, 40 + i * 4); c.head.look(0, .5 - 1.2 * fo, .75); c.head.say(fo > .9 and (f + 2 * i) % 9 < 3)
        for i in range(4):
            g = ka + 4 * i; vis(ms[i], f >= g + 2); ms[i].scale = (min(1, .5 + .25 * max(0, f - g - 1)),) * 2 + (1,); set_take(ms[i], f // 3); vis(lb[i], f >= g + 3); put(lb[i], (X[i], -2.32, -.02), (-14, (-3, 2, -2, 3)[i], 0), pop(f, g + 3)); 
        zi = [3.2, 2.2, 1.0, .10, .0, .05, 0][min(6, max(0, f - su + 3))]; q = (f - ka) / 4; i = min(3, max(0, int(q))); fr = (f - ka) % 4
        if f < ka - 2: put(ss, (0, -1.75, zi), (0, 3 * math.sin(f * .6) * (f > su), 0), 1.05)
        elif q < 4: k = [.35, 1, 1, .5][fr] if f >= ka else .3; put(ss, (X[i] - .42 * k, -1.90, .52 + .10 * k), (0, 105 * k, 0), .8)
        else: k = key(f, [(ka + 16, 0), (ka + 21, 1)]); put(ss, (.6 + 1.7 * k, -1.8, .6 + .9 * k), (0, 60 * k, 0), .8)
        vis(ss, f >= su - 3 and f < ka + 21); [set_take(o, f // 3) for o in ss.children]
        z = key(f, [(0, 0), (n, 1)], True); w.shoot(f, (.12 - .24 * z, -8.2 + .8 * z, 1.90), (0, 0, .62), (0, key(f, [(su - 4, .7), (su, -1.6)]), 1.2))
    return poz
# ---------------------------------------------------------------- 7: dort sut, dort kedi
def s7():
    w = Set(seed=7).table(w=12.); X = [-2.70 + 1.8 * i for i in range(4)]; sm = X[0] + .92; w.back('fon_yesil', sm - 4.5, 9, 8, 2.4, -1.2, 1, 3); w.back('fon_pas', sm + 4.5, 9, 8, 2.36, -1.2, -1, 4); [tape(f'bant{i}', .42, .13, r, (sm, 2.28, z)) for i, (z, r) in enumerate(((3.3, 8), (2.2, -11), (1.0, 5)))]
    cs = [Cat(f'c{i}', lerp(RAW, COOK, t), c, thin=th) for i, (t, c, th) in enumerate(((0, TABBY, 0), (.55, GREY, .35), (.8, GINGER, .55), (1., BW, .8)))]; yv = Cat('yavru', dict(COOK, scale=.8), GREY, thin=.9, vox=.032, hvox=.021); X0 = (-.05, -.18, 0, 0); sc = (.78, .74, .72, .70)
    for i, c in enumerate(cs): c.root.location = (X[i] + X0[i], .1, 0); c.root.scale = (sc[i],) * 3; c.side = -1
    yv.root.location = (X[1] + .58, -.35, 0); yv.side = 1
    for i, c in enumerate(('#5b7d5a', '#4f7fa0', '#c08a3a', '#a3553c')): b = put(bowl(f'k{i}', c, .34, .14), (X[i] - .05, -1.02, 0)); milk(f'k{i}', .26, .115, MILK[i], b); put(etiket(i, .74, .23, 80), (X[i] - .05, -1.46, -.02), (-14, (-3, 2, -2, 3)[i], 0))
    LX = [l.location.x for l in w.L]; w.camera((0, -7.4, 1.7), (0, 0, 1.0), 50, 2.3); n, sa, pa, ya, ko, se = S('n7'), S('sag'), S('past'), S('yavru'), S('kotu'), S('seker')
    def poz(f):
        cx = key(f, [(0, X[0]), (pa - 6, X[0] + .06), (pa + 3, X[1]), (ko - 7, X[1] + .06), (ko + 1, X[2]), (se - 5, X[2] + .08), (se + 3, X[3]), (n, X[3] + .04)])
        for i, c in enumerate(cs):
            on = abs(X[i] - cx) < 2.6; vis(c.root, on)
            if not on: continue
            c.use(0); cat_life(c, f, i * 5, ((8, 24, 44), (pa + 10, pa + 34), (ko + 3,), (se + 12, se + 26))[i], tail=(1.2, .5, .3, .15)[i])
        a, b, d, e = cs; hp = abs(math.sin((f - sa) * .6)) * .07 * (sa <= f < pa - 4); a.root.location.z = hp; dr = key(f, [(2, 0), (6, 1), (sa - 6, 1), (sa - 2, 0)]); head_rot(a, 16 * dr + 2 * math.sin(f * 1.1) * dr, 6 * math.sin(f * .3) * (1 - dr), 0, f, 10); a.head.look(0, -.8 * dr + .1, .7); a.head.say(dr > .8 and f % 4 < 2 or sa <= f < sa + 7); 
        if f >= sa + 7: a.head.blink(max(.45, blinks(f, (sa + 14,))))
        lk = key(f, [(ya - 4, 0), (ya, 1)]); head_rot(b, 8 * lk, 4 * math.sin(f * .2), 22 * lk, f, 20); b.head.look(.8 * lk, -.6 * lk, .8); b.head.blink(max(.25, blinks(f, (pa + 10, pa + 34))))
        vis(yv.root, pa - 8 <= f and abs(X[1] - cx) < 2.6); yv.use(0); yv.root.scale = (.30,) * 3; cat_life(yv, f, 9, (ya + 8, ya + 20), tail=.2); tt = key(f, [(ya + 2, 0), (ya + 12, 1)]); yv.root.rotation_euler[1] = rad(3 * math.sin(f * .7) * (1 - tt) + 7 * tt); head_rot(yv, 12 * tt, 10 * tt, -12, f, 30); yv.head.look(-.4, .3 - .8 * tt, .9); yv.head.blink(max(.45 * tt, blinks(f, (ya + 8, ya + 20))))
        head_rot(d, 10, 7 + 3 * math.sin(f * .2), 0, f, 40); d.head.look(0, -.5, .8); d.head.blink(max(.40, blinks(f, (ko + 3,))))
        q = key(f, [(se, 0), (se + 14, 1)]); head_rot(e, 6 + 14 * q, 5 + 8 * q, 0, f, 50); e.head.look(0, -.7, .9); e.head.blink(max(.35 + .25 * q, blinks(f, (se + 12, se + 26)))); e.root.rotation_euler[1] = rad(5 * q); e.root.scale = (.70 * (1 + .04 * q), .70, .70 * (1 - .07 * q))
        for l, x in zip(w.L, LX): l.location.x = x + cx
        k = 1 - .16 * key(f, [(ko - 4, 0), (se + 6, 1)]); w.E[:] = [420 * k, 80 * k, 240 * k] + w.E[3:]; z = key(f, [(0, 0), (n, 1)], True)
        w.shoot(f, (cx + .06, -6.8 + .5 * z, 1.75), (cx, 0, .66), (cx, -.45, 1.2))
    return poz
# ---------------------------------------------------------------- 8: kedi degilsin
def s8():
    w = Set(seed=8); plane('masa', 9, 6.5, M.tex('masa', .5, .02), (0, -2.75, 0)); put(mesh('kenar', box((0, .5, -.12), (4.5, .05, .12), .03), (-2, .4, -.3), (2, .6, .05), .03, M.flat('#5a3319', .5))); w.back('fon_yesil'); d = Human('sen', skin='#e0ab84', coat='#d9a02e', hair='#4a2d1c', kind='cocuk'); d.root.location = (.62, 1.0, -.05); d.root.scale = (1.0,) * 3
    c = Cat('b', RAW, TABBY); c.root.scale = (.70,) * 3; c.side = -1; b = put(bowl('k', '#5b7d5a', .30, .13), (-.78, -1.35, 0)); milk('k', .23, .105, MILK[0], b)
    es = empty('esit'); put(mesh('esit.g', union(box((0, 0, .10), (.23, .055, .05), .03), box((0, 0, -.10), (.23, .055, .05), .03)), (-.32, -.12, -.22), (.32, .12, .22), .011, M.clay('#efe6d2'), lumps=.008), parent=es); cz = put(mesh('esit.c', cap((-.14, -.05, -.27), (.14, -.05, .27), .045), (-.24, -.14, -.36), (.24, .06, .36), .011, M.clay('#b3262b'), lumps=.006), parent=es)
    so = empty('soru'); put(mesh('soru.g', union(chain([(.30 * math.cos(a), 0, .52 + .28 * math.sin(a)) for a in np.linspace(math.pi, -math.pi * .33, 12)] + [(.02, 0, .16), (0, 0, .02)], .088), ell((0, 0, -.26), .105), k=.02), (-.48, -.18, -.42), (.48, .18, .98), .015, M.clay('#f2c531'), lumps=.012), parent=so); ih = string('ih')
    w.camera((0, -8, 1.8), (0, 0, 1.3), 50, 2.4); n, ke, ins, de, ta = S('n8'), S('kediydi'), S('insan'), S('deney'), S('tartis')
    def poz(f):
        d.take(f // 3); d.root.location.z = -.05 + .014 * math.sin(f * .5); [set_take(o, f // 3) for q in (es, so) for o in q.children]; sk = key(f, [(ta - 4, 0), (ta, 1), (n - 8, 1), (n - 4, .3)]); wb = .02 * math.sin(f * .9) * sk
        d.mouth('o' if ins <= f < ins + 8 else 'duz' if f < n - 10 else 'gul'); d.blink(f in (5, 6, de, de + 1, n - 7)); [setattr(q.location, 'z', .60 + .04 * (ins <= f < ins + 8) + .03 * sk) for q in d.brow]
        [d.arm(sg, (sg * (.62 + .16 * sk), -.35 - .05 * sk, .10 + .46 * sk + wb), (-20 * sk, sg * 40 * sk, 0), 'acik') for sg in (1, -1)]
        lc = key(f, [(ke - 4, 0), (ke, 1), (ins - 2, 1), (ins + 2, 0)]); lu = key(f, [(de - 1, 0), (de + 4, 1), (n - 10, 1), (n - 6, 0)]); d.head.rotation_euler = (rad(-9 * lu + J(1, f, .4)), rad(5 * math.sin(f * .25) + 7 * sk), rad(-24 * lc - 12 * lu)); d.look(-.9 * lc - .5 * lu, .8 * lu)
        c.root.location = (-.72, -.45, .06 * abs(math.sin((f - ke) * .6)) * (ke <= f < ke + 6)); cat_life(c, f, 6, (3, ins + 6, n - 8)); head_rot(c, -13 * lu, key(f, [(ta, 0), (ta + 5, 13), (n - 6, 13), (n - 2, 0)]), 12 * lu + 18 * key(f, [(ins, 0), (ins + 3, 1), (de - 2, 1), (de + 2, 0)]), f, 95); c.head.look(.5 * lu, .85 * lu, .6 + .35 * lu); c.head.say(ke <= f < ke + 5 or n - 7 <= f < n - 3)
        ez = [2.6, 1.7, 1.0, 1.10, 1.05][min(4, max(0, f - ke + 1))]; ou = key(f, [(de - 5, 0), (de, 1)]); put(es, (-.02, -.75, ez + 1.32 + ou * 2.4), (0, 4 * math.sin(f * .4), 0), 1.1); vis(es, f >= ke - 1 and ou < 1); vis(cz, f >= ins + 4 and ou < 1); cz.scale = (pop(f, ins + 4),) * 3
        sz = [4.2, 3.5, 2.95, 2.62, 2.78, 2.70][min(5, max(0, f - de + 2))]; sw = 9 * math.sin(f * .33) * (f > de); put(so, (-.05 + sw * .008, -.35, sz), (0, sw, 0), .92); vis(so, f >= de - 2); set_tube(ih, [(-.05 + sw * .008 + .012 * sw * 0, -.35, sz + .80), (-.05, -.35, sz + 1.6), (-.05, -.35, sz + 2.6)], .006); vis(ih, f >= de - 2)
        q = key(f, [(0, 0), (n, 1)], True); w.shoot(f, (.1, -8.7 + .5 * q, 1.95), (0, 0, 1.16), (0, -.4, 1.4))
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
