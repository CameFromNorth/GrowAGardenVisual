"""Esyalar + insan kuklasi"""
import bpy, math, random, os, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from sdf import *; import mats as M; from kukla import tube, set_tube, empty
from sahne import link
F = 'font/'
def put(o, loc=None, rot=None, sc=None, parent=None):
    if parent: o.parent = parent
    if loc is not None: o.location = loc
    if rot is not None: o.rotation_euler = [math.radians(a) for a in rot]
    if sc is not None: o.scale = (sc,) * 3 if not hasattr(sc, '__len__') else sc
    return o
def bowl(name, color, r=.46, h=.20, parent=None):
    e = empty(name, parent=parent)
    o = mesh(name + '.k', sub(inter(ell((0, 0, h * 1.25), (r, r, h * 1.45)), box((0, 0, h * .5), (2, 2, h * .5), .02), k=.03), ell((0, 0, h * 1.5), (r * .87, r * .87, h * 1.2)), k=.03),
             (-r - .1, -r - .1, -.05), (r + .1, r + .1, h + .1), .016, M.clay(color), lumps=.010, boil=.003); o.parent = e; e['p'] = 1; return e
def steak(name, cooked=False, parent=None, bone=True):
    """ayakta (xz) duran biftek; yuzu -Y"""
    e = empty(name, parent=parent)
    o2 = lambda p: smin(ell((-.10, 0, .04), (.42, 9, .33))(p), ell((.27, 0, -.15), (.27, 9, .20))(p), .22)
    body = lambda p: -smin(-o2(p), -(np.abs(p[..., 1]) - .075), .09)
    fat = lambda p: -(o2(p) + .055)
    rim = lambda p: np.maximum(fat(p), -(p[..., 0] * .5 + p[..., 2] + .16))
    lo, hi = (-.62, -.18, -.45), (.62, .18, .46)
    add = lambda n, f, c, **k: put(mesh(f'{name}.{n}', f, lo, hi, .0125, c if not isinstance(c, str) else M.clay(c, wet=0 if cooked else .35), **k), parent=e)
    if not cooked:
        add('et', body, '#a3262b', lumps=.012, boil=.004); add('yag', raised(body, rim, .012, .02), '#ecd9c4', lumps=.005, boil=.003)
        mb = front([([(-.30, .10), (-.16, .16)], .012, .006), ([(-.05, -.02), (.08, -.10)], .013, .006), ([(.16, -.12), (.30, -.10)], .011, .006), ([(-.34, -.05), (-.22, -.10)], .010, .006), ([(.02, .18), (.14, .20)], .010, .005)], .5)
        add('mermer', raised(body, mb, .008, .012), '#d98d85', lumps=.002, boil=.002)
    else:
        add('et', body, '#6e3d22', lumps=.014, boil=.004); add('yag', raised(body, rim, .012, .02), '#c79a5c', lumps=.005, boil=.003)
        gr = front([([(-.50 + i * .19, -.34), (-.26 + i * .19, .34)], .020, .020) for i in range(5)], .5)
        add('izgara', raised(body, lambda p: np.maximum(gr(p), o2(p) + .075), .007, .015), '#2c1711', lumps=.003, boil=.002)
    if bone: add('kemik', raised(body, front([([(-.13, .12), (-.10, .02)], .055, .040)], .5), .022, .03), '#efe6d2', lumps=.004, boil=.002)
    return e
def text_tex(path, text, w, h, font, size, fg, bg, torn=True, lines=None, seed=0, extra=None):
    r = random.Random(seed); im = Image.new('RGB', (w, h), bg); d = ImageDraw.Draw(im)
    n = np.random.default_rng(seed); a = np.asarray(im).astype(np.float32); a += n.normal(0, 5, (h, w, 1)); 
    for _ in range(260):
        x, y = n.integers(0, w), n.integers(0, h); L = n.integers(5, 26); a[y:y + 1, x:x + L] += n.normal(0, 18)
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im); ls = text.split('\n'); f = ImageFont.truetype(F + font, size); H = size * 1.02 * len(ls); y = (h - H) / 2 - size * .10
    for l in ls:
        W = sum(d.textlength(c, f) + size * .02 for c in l); x = (w - W) / 2
        for c in l:   # her harf elle: hafif kayik
            t = Image.new('L', (size * 2, size * 2), 0); ImageDraw.Draw(t).text((size * .5, size * .3), c, 255, f); t = t.rotate(r.uniform(-4, 4), Image.BICUBIC)
            im.paste(Image.new('RGB', t.size, fg), (int(x - size * .5), int(y - size * .3 + r.uniform(-.03, .03) * size)), t); x += d.textlength(c, f) + size * .02
        y += size * 1.02
    if extra: extra(im, ImageDraw.Draw(im))
    im.save(path); return path
def card(name, path, w, h, th=.03, seed=0, parent=None, mat=None, wob=.009):
    """elle kesilmis mukavva; on yuzu -Y, alt kenari z=0"""
    r = random.Random(seed); pts = []; n = 7
    def ed(a, b):
        for i in range(n): t = i / n; pts.append((a[0] + (b[0] - a[0]) * t + r.uniform(-wob, wob), a[1] + (b[1] - a[1]) * t + r.uniform(-wob, wob)))
    ed((-w / 2, 0), (w / 2, 0)); ed((w / 2, 0), (w / 2, h)); ed((w / 2, h), (-w / 2, h)); ed((-w / 2, h), (-w / 2, 0)); m = len(pts)
    vs = [(x, 0, z) for x, z in pts] + [(x, th, z) for x, z in pts]; fs = [tuple(range(m)), tuple(range(2 * m - 1, m - 1, -1))] + [(i, i + m, (i + 1) % m + m, (i + 1) % m) for i in range(m)]
    me = bpy.data.meshes.new(name); me.from_pydata(vs, [], fs); uv = me.uv_layers.new()
    for l in me.loops: v = me.vertices[l.vertex_index].co; uv.data[l.index].uv = (v.x / w + .5, v.z / h)
    me.materials.append(mat or M.image(os.path.abspath(path), name=name)); me.materials.append(M.flat('#a9855a', .9, name='mukavva_kenar'))
    for i, p in enumerate(me.polygons): p.material_index = 0 if i == 0 else 1
    o = link(bpy.data.objects.new(name, me)); o.parent = parent; return o
def sign(name, text, w=.9, h=.42, fg=(40, 26, 18), bg=(226, 205, 163), size=150, seed=1, stick=False, parent=None, font='CaveatBrush.ttf', color=None):
    e = empty(name, parent=parent); p = text_tex(f'out/tex/{name}.png', text, int(w * 480), int(h * 480), font, size, fg, bg, seed=seed); c = card(name + '.k', p, w, h, seed=seed, parent=e)
    if stick:
        c.location.z = .30; tube(name + '.cop', [(0, .035, 0), (0, .035, .2), (0, .035, .30 + h * .8)], .022, M.flat('#c9a56b', .7, name='cop'), parent=e)
        put(mesh(name + '.ayak', inter(ell((0, .03, 0), (.16, .13, .11)), lambda p: -p[..., 2]), (-.25, -.2, -.02), (.25, .25, .2), .014, M.clay(color or '#6a7f8c')), parent=e)
    else: c.rotation_euler[0] = math.radians(-9)
    return e
def tape(name, w=.5, h=.13, rot=0, loc=(0, 0, 0), parent=None):
    o = card(name, None, w, h, .004, seed=hash(name) % 99, parent=parent, mat=M.flat('#d9c893', .55, name='bant'), wob=.006); put(o, loc, (0, rot, 0)); return o
def cotton(name, r=.2, seed=0, parent=None, fuzz=520):
    """gercek pamuk: puruzlu govde + yuzlerce ince lif"""
    e = empty(name, parent=parent); rr = np.random.default_rng(seed); cs = [(rr.normal(0, r * .55, 3), rr.uniform(r * .45, r * .8)) for _ in range(6)]
    f0 = union(*[ell(tuple(c), k) for c, k in cs], k=r * .5); f = lambda p: f0(p) + r * .10 * lump(p, seed + 5, 6 / r * .5) + r * .05 * lump(p, seed + 9, 14 / r * .5)
    put(mesh(name + '.g', f, (-2.4 * r,) * 3, (2.4 * r,) * 3, r / 13, M.cotton(), lumps=r * .14, lfreq=1.4 / r, boil=r * .05), parent=e)
    cu = bpy.data.curves.new(name + '.lif', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = r * .0085; cu.bevel_resolution = 0; cu.materials.append(M.flat('#f3f0e8', 1., name='lif'))
    for i in range(fuzz):
        c, k = cs[i % 6]; d = rr.normal(size=3); d /= np.linalg.norm(d); t = np.cross(d, rr.normal(size=3)); p = c + d * k * .9; sp = cu.splines.new('POLY'); n = 6; sp.points.add(n - 1); L = rr.uniform(.25, .75) * r
        for j in range(n): q = p + d * L * .45 * math.sin(j / (n - 1) * 2.2) + t * L * (j / (n - 1)) ** 1.3; sp.points[j].co = (*q, 1); sp.points[j].radius = 1 - .7 * j / (n - 1)
    put(link(bpy.data.objects.new(name + '.lif', cu)), parent=e); return e
def steam(name, h=.8, r=.075, seed=0, parent=None, n=4, fuzz=420):
    """pamuktan didilmis buhar seridi: n ayri kivrim, sirayla degisince yukari akar"""
    e = empty(name, parent=parent); rr = np.random.default_rng(seed); sh = rr.uniform(0, 6)
    for a in range(n):
        q = empty(f'{name}.{a}', parent=e); T = np.linspace(0, 1, 9); ph = 2 * math.pi * a / n
        P = [(h * .15 * (.35 + t) * math.sin(6.2 * t - ph + sh), h * .04 * math.cos(5 * t - ph), t * h) for t in T]; R = [r * (.30 + 1.0 * math.sin(math.pi * min(1, t * .93 + .10)) ** .8 * (1 + .22 * math.sin(11 * t - ph))) for t in T]
        f0 = union(*[cap(P[i], P[i + 1], R[i], R[i + 1]) for i in range(8)], k=r * .5); f = lambda p, f0=f0, a=a: f0(p) + r * .30 * lump(p, seed + a, 1.1 / r)
        put(mesh(f'{name}.{a}.g', f, (-h * .22 - 2 * r, -h * .05 - 2 * r, -2 * r), (h * .22 + 2 * r, h * .05 + 2 * r, h + 2 * r), r / 7, M.cotton(), lumps=r * .12, lfreq=1.6 / r, boil=0, takes=1), parent=q)
        cu = bpy.data.curves.new(f'{name}.{a}.lif', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = r * .014; cu.bevel_resolution = 0; cu.materials.append(M.flat('#f3f0e8', 1., name='lif'))
        for i in range(fuzz):
            t = rr.uniform(0, 1) * 7.999; j = int(t); c = np.array(P[j]) * (1 - t + j) + np.array(P[j + 1]) * (t - j); k = R[j]; d = rr.normal(size=3); d /= np.linalg.norm(d); g = np.cross(d, rr.normal(size=3)) + (0, 0, .8); L = rr.uniform(.4, 1.3) * r
            sp = cu.splines.new('POLY'); sp.points.add(5)
            for m in range(6): u = m / 5; w = c + d * k * .85 + d * L * .4 * math.sin(u * 2.2) + g * L * u ** 1.3; sp.points[m].co = (*w, 1); sp.points[m].radius = 1 - .7 * u
        put(link(bpy.data.objects.new(f'{name}.{a}.lif', cu)), parent=q)
    e['n'] = n; return e
def steam_pose(e, f, on=True):
    """2 karede bir sonraki kivrim"""
    k = (f // 2) % e['n']
    for q in e.children:
        v = on and q.name.endswith(f'.{k}')
        for o in q.children: o.hide_render = o.hide_viewport = not v
def flame(name, r=.2, seed=0, parent=None):
    e = empty(name, parent=parent)
    for j, (c, k, dy) in enumerate((('#d8481c', 1., 0), ('#f0922a', .70, -.12), ('#f8d75a', .42, -.22))):
        f = lambda p, k=k, dy=dy: union(cap((0, dy, .34 * k), (.10 * k, dy, .72 * k), .36 * k, .20 * k), cap((.10 * k, dy, .72 * k), (-.02 * k, dy, 1.25 * k), .20 * k, .015), cap((-.20 * k, dy, .34 * k), (-.30 * k, dy, .85 * k), .2 * k, .015), k=.12)(p / r) * r
        m = M.clay(c); b = [n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'][0]; b.inputs['Emission Color'].default_value = M.hexc(c); b.inputs['Emission Strength'].default_value = .9
        put(mesh(f'{name}.{j}', f, (-.6 * r, -.6 * r, -.05 * r), (.6 * r, .45 * r, 1.4 * r), r / 26, m, lumps=.02 * r, lfreq=2 / r, boil=.05 * r), parent=e)
    return e
def ball(name, r=.1, face=True, parent=None, color='#f2c531'):
    """taurin topu: gulen sari kil"""
    e = empty(name, parent=parent); put(mesh(name + '.t', ell((0, 0, 0), r), (-r * 1.3,) * 3, (r * 1.3,) * 3, r / 12, M.clay(color), lumps=r * .06, lfreq=.5 / r, boil=r * .03), parent=e)
    if face:
        g = lambda x, z: (x * r, -r * math.sqrt(max(0, 1 - x * x - z * z)) * .98, z * r); dk = M.clay('#2a1a12')
        f = union(ell(g(.34, .22), (r * .12, r * .1, r * .17)), ell(g(-.34, .22), (r * .12, r * .1, r * .17)), chain([g(-.38, -.18), g(-.2, -.36), g(0, -.42), g(.2, -.36), g(.38, -.18)], r * .055))
        put(mesh(name + '.y', f, (-r * .7, -r * 1.2, -r * .7), (r * .7, -r * .4, r * .7), r / 22, dk, lumps=0, boil=0, takes=1), parent=e)
    return e
def pot(name, parent=None, color='#3f6f86'):
    e = empty(name, parent=parent); R, H = .62, .62
    f = sub(cyl((0, 0, H / 2), R, H / 2, .05), cyl((0, 0, H / 2 + .07), R - .07, H / 2, .04), k=.02); f = union(f, *[lambda p, sg=sg: np.linalg.norm(np.stack([np.hypot(p[..., 0] - sg * (R + .04), p[..., 2] - H * .72) - .115, p[..., 1]], -1), axis=-1) - .035 for sg in (1, -1)], k=.03)
    put(mesh(name + '.k', f, (-.95, -.75, -.05), (.95, .75, .75), .018, M.clay(color, wet=.4, rough=.4), lumps=.012, boil=.004), parent=e)
    rim = lambda p: np.linalg.norm(np.stack([np.hypot(p[..., 0], p[..., 1]) - (R - .03), p[..., 2] - H], -1), axis=-1) - .045
    put(mesh(name + '.r', rim, (-.75, -.75, H - .1), (.75, .75, H + .1), .016, M.clay('#e8dcc4', wet=.3), lumps=.006, boil=.003), parent=e)
    wv = lambda p: inter(cyl((0, 0, H - .13), R - .08, .07, .02), lambda q: q[..., 2] - (H - .10 + .035 * lump(q, 4, 2.2)))(p)
    put(mesh(name + '.su', wv, (-.6, -.6, H - .25), (.6, .6, H + .05), .016, M.clay('#a9c9cf', wet=.9, rough=.25), lumps=.02, boil=.022), parent=e); return e
class Human:
    """masanin arkasindan bele kadar gorunen kil insan; kok = masa hizasi"""
    def __init__(s, name, skin='#d9a27c', coat='#e6e2d6', shirt='#7f9db0', hair='#8d8a86', kind='doktor', parent=None):
        s.root = empty(name, parent=parent); s.n = name; s.skin = skin
        A = lambda n, f, lo, hi, v, c, par=s.root, **k: put(mesh(f'{name}.{n}', f, lo, hi, v, M.clay(c) if isinstance(c, str) else c, **k), parent=par)
        body = union(ell((0, .05, .45), (.56, .34, .66)), both(ell((.42, .05, .82), (.22, .22, .24))), box((0, .05, -.2), (.55, .32, .5), .2), k=.25)
        A('govde', body, (-.9, -.6, -.5), (.9, .6, 1.4), .022, coat, lumps=.018, boil=.006)
        s.head = empty(name + '.bas', (0, 0, 1.22), s.root)
        if kind == 'doktor':
            A('gomlek', raised(body, front([([(0, 1.12), (0, .45)], .20, .02)], .1), .008, .02), (-.4, -.6, .2), (.4, .2, 1.3), .016, shirt, lumps=.004)
            A('kravat', raised(body, front([([(0, .98), (0, .90)], .045, .035), ([(0, .88), (0, .42)], .035, .062)], .1), .030, .03), (-.3, -.6, .2), (.3, .2, 1.3), .013, '#8c3b2e', lumps=.004)
            A('yaka', raised(body, both(front([([(.10, 1.10), (.20, .92)], .05, .055), ([(.20, .92), (.045, .40)], .055, .02)], .1)), .034, .03), (-.5, -.6, .2), (.5, .2, 1.3), .016, '#f0ece0', lumps=.005)
        else:
            A('kapus', union(raised(body, lambda p: np.abs(np.hypot(p[..., 0], (p[..., 2] - 1.10) * 1.25) - .26) - .07, .05, .05)), (-.6, -.6, .5), (.6, .5, 1.45), .018, coat, lumps=.008)
            A('ip', raised(body, both(front([([(.10, .86), (.11, .58)], .014, .014), ([(.11, .57), (.11, .54)], .026, .026)], .1)), .03, .02), (-.3, -.6, .3), (.3, .2, 1.1), .011, '#efe6d2', lumps=.002)
        H = union(ell((0, 0, .42), (.42, .40, .44)), ell((0, -.04, .18), (.34, .34, .28)), cap((0, .03, .1), (0, .03, -.18), .17, .19), k=.14)
        hf = union(H, both(ell((.43, .04, .34), (.075, .11, .135))), k=.04); hf = sub(hf, both(ell((.47, -.03, .34), (.04, .06, .08))), k=.03)
        s.hf = hf; A('kafa', hf, (-.62, -.55, -.35), (.62, .55, 1.0), .016, skin, s.head, lumps=.010, boil=.005)
        A('burun', ell((0, -.44, .32), (.085, .10, .095)), (-.15, -.6, .15), (.15, -.25, .5), .011, '#cf8468' if kind == 'doktor' else '#d9957a', s.head, lumps=.004)
        s.eyes = []; bead = M.flat('#0c0a09', .12, name='boncuk'); wh = M.flat('#f1ece0', .3, name='gozak')
        for sg in (1, -1):
            e = empty(f'{name}.goz{sg}', (sg * .16, surf_y(hf, .16, .45) + .02, .45), s.head)
            put(mesh(f'{name}.gz{sg}', ell((0, 0, 0), (.088, .06, .10)), (-.12,) * 3, (.12,) * 3, .009, wh, lumps=0, boil=0, takes=1), parent=e)
            p = put(mesh(f'{name}.gb{sg}', ell((0, 0, 0), .042), (-.06,) * 3, (.06,) * 3, .007, bead, lumps=0, boil=0, takes=1), (0, -.045, 0), parent=e)
            l = put(mesh(f'{name}.gk{sg}', ell((0, 0, 0), (.098, .075, .11)), (-.13,) * 3, (.13,) * 3, .010, M.clay(skin), lumps=.002, boil=0, takes=1), parent=e); l.hide_render = True
            s.eyes.append((e, p, l))
        yb = lambda x, z: surf_y(hf, x, z) - .012
        s.brow = []
        for sg in (1, -1):
            b = put(mesh(f'{name}.kas{sg}', chain([(-.085, 0, -.01), (0, 0, .02), (.085, 0, -.012)], .026), (-.14, -.06, -.06), (.14, .06, .08), .010, M.clay(hair), lumps=.004), (sg * .165, yb(.165, .60), .60), parent=s.head); s.brow.append(b)
        s.mouths = {}
        mz = .10; dk = M.clay('#4a1c18'); line = M.clay('#5a2a20')
        s.mouths['gul'] = A('mg', chain([(x, yb(x, mz - .055 + 2.2 * x * x), mz - .055 + 2.2 * x * x) for x in (-.15, -.1, -.05, 0, .05, .1, .15)], .015), (-.22, -.6, -.05), (.22, -.1, .22), .009, line, s.head, lumps=0, boil=0, takes=1)
        s.mouths['duz'] = A('md', chain([(x, yb(x, mz - .03), mz - .03) for x in (-.09, 0, .09)], .015), (-.2, -.6, -.05), (.2, -.1, .2), .009, line, s.head, lumps=0, boil=0, takes=1)
        s.mouths['a'] = A('ma', ell((0, yb(0, mz - .04) + .03, mz - .04), (.095, .05, .065)), (-.2, -.6, -.1), (.2, -.1, .2), .009, dk, s.head, lumps=.003, boil=0, takes=1)
        s.mouths['o'] = A('mo', ell((0, yb(0, mz - .04) + .03, mz - .04), (.05, .05, .055)), (-.2, -.6, -.1), (.2, -.1, .2), .009, dk, s.head, lumps=.003, boil=0, takes=1)
        s.mouths['e'] = A('me', ell((0, yb(0, mz - .035) + .03, mz - .035), (.12, .05, .035)), (-.2, -.6, -.1), (.2, -.1, .2), .009, dk, s.head, lumps=.003, boil=0, takes=1)
        if kind == 'doktor':
            A('sac', both(union(ell((.40, .10, .52), (.10, .26, .20)), ell((.30, .30, .50), (.2, .16, .28)), k=.08)), (-.62, -.3, .1), (.62, .6, .9), .016, hair, s.head, lumps=.03, lfreq=5, boil=.008)
            A('biyik', both(chain([(.02, yb(.02, .185) - .01, .185), (.09, yb(.09, .18) - .01, .185), (.19, yb(.19, .15), .145)], .042, .018)), (-.3, -.62, .02), (.3, -.1, .3), .011, hair, s.head, lumps=.012, lfreq=6)
            gm = M.flat('#2b2521', .3, .6, 'tel')
            for sg in (1, -1):
                c = [(sg * .165 + .125 * math.cos(a), surf_y(hf, .165, .45) - .075, .45 + .125 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 17)]
                tube(f'{name}.cam{sg}', c, .011, gm, parent=s.head, smooth=False, res=2); tube(f'{name}.sap{sg}', [(sg * .29, c[0][1], .46), (sg * .42, -.2, .46), (sg * .44, .05, .42)], .010, gm, parent=s.head, res=2)
            tube(f'{name}.kopru', [(-.045, c[0][1], .47), (0, c[0][1] - .01, .49), (.045, c[0][1], .47)], .011, gm, parent=s.head, res=2)
        else:
            rr = np.random.default_rng(12); tufts = []
            for i in range(26):
                a1 = rr.uniform(0, 6.283); q = rr.uniform(.1, 1) ** .6; x, y = .36 * q * math.cos(a1), .02 + .34 * q * math.sin(a1); z = .42 + .44 * math.sqrt(max(0, 1 - (x / .43) ** 2 - ((y) / .42) ** 2)); s1 = rr.uniform(.8, 1.2)
                m1 = (x * 1.12 + .05, y * 1.1 - .05, z + .10 * s1); tufts.append(union(cap((x, y, z - .02), m1, .095, .065), cap(m1, (m1[0] + .10 * s1, m1[1] - .07, m1[2] + .055 * s1), .065, .018), k=.02))
            A('sac', inter(union(grow(H, .035), *tufts, k=.035), lambda p: -(p[..., 2] - (.66 - .75 * np.clip(p[..., 1] + .16, 0, .5))), k=.04), (-.65, -.7, .2), (.75, .65, 1.25), .016, hair, s.head, lumps=.015, lfreq=5, boil=.008)
        s.arms = {}; s.hands = {}
        for sg in (1, -1):
            s.arms[sg] = tube(f'{name}.kol{sg}', [(0, 0, 0)] * 4, .13, M.clay(coat), parent=s.root)
            pal = union(ell((0, 0, .07), (.10, .06, .115)), *[cap((-.066 + i * .044, 0, .14), (-.085 + i * .058, -.01, .27 + (.02 if i in (1, 2) else 0)), .032, .026) for i in range(4)], cap((sg * -.07, -.01, .06), (sg * -.165, -.03, .15), .038, .028), k=.018)
            fist = union(ell((0, 0, .10), (.115, .095, .115)), *[cap((-.075 + i * .05, -.085, .15), (-.075 + i * .05, -.095, .06), .032, .03) for i in range(4)], k=.02); grip = union(box((sg * .02, .0, .125), (.105, .075, .115), .06), *[cap((sg * .085, -.075, .045 + i * .054), (sg * (-.085 + .012 * abs(i - 1.6)), -.088, .042 + i * .054), .034, .033) for i in range(4)], k=.010)
            thumb = union(grip, cap((sg * .055, -.045, .20), (sg * -.005, -.055, .275), .058, .054), cap((sg * -.005, -.055, .275), (sg * .022, -.050, .345), .054, .046), k=.022)
            hs = {}
            for k, f in (('acik', pal), ('yumruk', fist), ('basparmak', thumb)): 
                hs[k] = A(f'el{sg}{k}', f, (-.22, -.16, -.08), (.22, .13, .42), .0115, skin, lumps=.006, boil=.003); hs[k].hide_render = k != 'acik'
            s.hands[sg] = hs
        s.arm(1, (.62, -.35, .10)); s.arm(-1, (-.62, -.35, .10)); s.mouth('gul')
    def arm(s, sg, hand, rot=(0, 0, 0), kind='acik', elbow=None):
        sh = np.array((sg * .50, .02, .84)); h = np.array(hand, float); mid = (sh + h) / 2 + np.array((sg * .20, .05, -.18)) if elbow is None else np.array(elbow)
        set_tube(s.arms[sg], [tuple(sh), tuple(sh * .4 + mid * .6), tuple(mid * .5 + h * .5), tuple(h)], .145, lambda t: 1 - .22 * t)
        for k, o in s.hands[sg].items():
            o.hide_render = k != kind; o.location = h; o.rotation_euler = [math.radians(a) for a in rot]
    def mouth(s, k):
        for q, o in s.mouths.items(): o.hide_render = q != k
    def blink(s, on):
        for e, p, l in s.eyes: l.hide_render = not on
    def look(s, x, z):
        for e, p, l in s.eyes: p.location = (x * .04, -.045 + .012 * (abs(x) + abs(z)), z * .045)
    def take(s, i):
        for o in s.root.children_recursive:
            if 'takes' in o: set_take(o, i)
