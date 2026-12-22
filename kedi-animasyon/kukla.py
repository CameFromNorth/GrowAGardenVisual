"""Kuklalar: kedi, doktor. Hepsi elle yogrulmus kil parcalarindan."""
import bpy, math, random, numpy as np
from sdf import *
import mats as M

def empty(name, loc=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, None); o.location = loc; o.parent = parent
    bpy.context.collection.objects.link(o); return o

def tube(name, pts, r, mat, taper=None, res=6, parent=None, smooth=True):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 1.0; cu.bevel_resolution = res; cu.use_fill_caps = True
    cu.resolution_u = 6
    sp = cu.splines.new('NURBS' if smooth else 'POLY'); sp.points.add(len(pts) - 1)
    if smooth: sp.use_endpoint_u = True; sp.order_u = min(4, len(pts))
    ob = bpy.data.objects.new(name, cu); cu.materials.append(mat); bpy.context.collection.objects.link(ob); ob.parent = parent
    set_tube(ob, pts, r, taper); return ob

def set_tube(ob, pts, r, taper=None):
    sp = ob.data.splines[0]; n = len(pts)
    for i, p in enumerate(pts):
        sp.points[i].co = (*p, 1); sp.points[i].radius = r * (taper(i / (n - 1)) if taper else 1)

RAW = dict(W=.61, H=.53, D=.51, cheek=.35, cx=.31, cz=-.10, flat=0., scale=1.0, ear=1.0, muz=1.0, sunk=0.)
COOK = dict(W=.47, H=.40, D=.50, cheek=.17, cx=.27, cz=-.14, flat=.17, scale=.84, ear=1.08, muz=.86, sunk=.07)
def lerp(a, b, t): return {k: a[k] + (b[k] - a[k]) * t for k in a}

TABBY = dict(fur='#8d6a45', stripe='#33231a', white='#e9dfcb', nose='#c0705f', inner='#cf8f7c', iris='#c8b23c', rim='#55702a')
GINGER = dict(fur='#c08a55', stripe='#7a4322', white='#efe4cf', nose='#cc7a68', inner='#d99a86', iris='#a9a24a', rim='#4d5c2c')
GREY = dict(fur='#77777a', stripe='#34353b', white='#e8e4da', nose='#b8727a', inner='#cf9a98', iris='#d8a83a', rim='#7a4a1c')

class Head:
    def __init__(s, name, P, C, parent=None, vox=.014, takes=TAKES, whisk=True):
        s.root = empty(name, parent=parent); s.root.scale = (P['scale'],) * 3; s.P = P
        W, H, D, ch, cx, cz = (P[k] for k in ('W', 'H', 'D', 'cheek', 'cx', 'cz')); mz = P['muz']; fl = P['flat']
        skull = ell((0, .02, .06), (W, D, H))
        if fl: skull = inter(skull, box((0, 0, -.9 + (H + .06 - fl)), (2, 2, .9), .02), k=.22)
        parts = [skull, both(ell((cx, -.16, cz), (ch, ch * .98, ch * .86))),
                 cap((0, -.34, .13), (0, -.50, -.06), .16, .12)]
        head = union(*parts, k=.16)
        if P['sunk']: head = sub(head, both(ell((W * .82, -.40, -.17), (.14, .2, .17))), k=.18)
        muz = union(both(ell((.115 * mz, -.50, -.19), (.165 * mz, .15, .125 * mz))), ell((0, -.44, -.31), (.13 * mz, .11, .09)), k=.05)
        head = union(head, muz, k=.07)
        ex, ez = .245 * (W / .60) ** .5, .10
        zt = .06 + H - fl
        ea = P['ear']
        def ear(p):
            q = p.copy(); q[..., 1] = (q[..., 1] - .03) * 2.0
            return cap((W * .62, 0, zt - .14), (W * .80, 0, zt + .27 * ea), .215, .045)(q) * .62
        ears = both(ear)
        head_e = union(head, ears, k=.06)
        socket = both(ell((ex, surf_y(head, ex, ez) + .02, ez), (.15, .10, .13)))
        full = sub(head_e, socket, k=.06)
        inner_r = both(lambda p: cap((W * .635, p.min() * 0, zt - .05), (W * .775, 0, zt + .19 * ea), .115, .02)(p * V(1, .0, 1)))
        full = sub(full, inter(inner_r, lambda p: p[..., 1] + .055), k=.03)
        s.f = full; lo = (-.95, -.80, -.62); hi = (.95, .62, 1.05)
        def add(n, f, col, lo=lo, hi=hi, vox=vox, **k):
            o = mesh(f'{name}.{n}', f, lo, hi, vox, M.clay(col) if isinstance(col, str) else col, takes=takes, **k); o.parent = s.root; return o
        s.skin = add('kafa', full, C['fur'], lumps=.012, boil=.005)
        # beyaz agiz + burun koprusu: ustune bastirilmis kil
        wr = union(both(ell((.13 * mz, -.5, -.20), (.215 * mz, .3, .175))), ell((0, -.46, -.33), (.17 * mz, .25, .13)),
                   front([([(0, -.05), (0, .18), (0, .34)], .075, .028)]), k=.05)
        s.white = add('beyaz', raised(full, wr, .011, .022), C['white'], lumps=.004, boil=.003, lo=(-.5, -.8, -.6), hi=(.5, .1, .6), vox=vox * .85)
        # alin seritleri + yanaklar
        st = [([(.075, .30), (.085, .42), (.07, .56)], .026, .020), ([(.20, .29), (.235, .40), (.25, .52)], .027, .016), ([(0, .44), (0, .60)], .020, .016),
              ([(ex + .15, .06), (W * .84, .02), (W * 1.0, -.03)], .022, .015), ([(ex + .12, -.07), (W * .80, -.15), (W * 1.02, -.21)], .024, .013),
              ([(ex + .06, -.17), (W * .70, -.29)], .018, .010)]
        allst = front([x for q in st for x in (q, ([(-a, b) for a, b in q[0]], q[1] * .93, q[2]))], ymax=.12)
        s.stripe = add('serit', raised(full, allst, .012, .018), C['stripe'], lumps=.003, boil=.003, hi=(.95, .15, .75), vox=vox * .85)
        s.inner = add('kulakici', raised(full, inter(grow(inner_r, -.012), lambda p: p[..., 1] - .06), .006, .02), C['inner'], lumps=.003, boil=.002, lo=(-.95, -.35, .15))
        # burun + agiz
        ny = surf_y(full, 0, -.095)
        s.nose = add('burun', union(both(ell((.032, ny + .005, -.085), (.052, .045, .030))), ell((0, ny + .0, -.112), (.034, .042, .034)), k=.03), C['nose'], lumps=.002, boil=.002, lo=(-.15, -.75, -.22), hi=(.15, -.3, .02), vox=.007)
        def onsurf(pts, r):
            return chain([(x, surf_y(full, x, z) - .008, z) for x, z in pts], r)
        w = .13 * mz
        mouth = union(onsurf([(0, -.135), (0, -.17), (0, -.215)], .0105), *[onsurf([(0, -.215), (sg * w * .4, -.245), (sg * w * .8, -.250), (sg * w * 1.15, -.225)], .011) for sg in (1, -1)])
        s.mouth = add('agiz', mouth, C['stripe'], lumps=0, boil=0, lo=(-.35, -.80, -.36), hi=(.35, -.2, -.1), vox=.007)
        # acik agiz (degistirme parcasi)
        oy = surf_y(full, 0, -.29)
        s.open = add('agizacik', ell((0, oy + .02, -.29), (.085, .06, .075)), M.clay('#5b2220', wet=.3), lumps=.003, boil=.003, lo=(-.2, -.8, -.45), hi=(.2, -.2, -.15), vox=.008)
        s.open.hide_render = True
        # gozler: cam boncuk
        s.eyes = []; s.lids = []; em = M.eye(C['iris'], C['rim']); er = .128
        for sg in (1, -1):
            y = surf_y(full, ex, ez) + er * .52
            me = bpy.data.meshes.get('gozkure')
            if not me:
                import bmesh; bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=1); me = bpy.data.meshes.new('gozkure'); bm.to_mesh(me); bm.free(); me.shade_smooth()
            m2 = me.copy(); m2.materials.append(em)
            e = bpy.data.objects.new(f'{name}.goz{sg}', m2); bpy.context.collection.objects.link(e); e.parent = s.root
            e.location = (sg * ex, y, ez); e.scale = (er,) * 3; e['pupil'] = .45; s.eyes.append(e)
            lid = []
            for up in (1, -1):
                sh = sub(inter(ell((0, 0, 0), er * 1.13), lambda p, up=up: -up * p[..., 2] + .0, k=.02), ell((0, 0, 0), er * 1.005))
                o = mesh(f'{name}.kapak{sg}{up}', sh, (-.18,) * 3, (.18,) * 3, .009, M.clay(C['fur']), lumps=.003, boil=0, takes=1)
                o.parent = s.root; o.location = e.location; o['up'] = up; o['sg'] = sg; lid.append(o)
            s.lids.append(lid)
        # biyiklar: misina
        s.whisk = []
        if whisk:
            wm = M.flat('#efe9da', .35, name='misina')
            for sg in (1, -1):
                for i, (dz, up) in enumerate([(.02, .16), (-.03, .02), (-.075, -.13)]):
                    x0 = .15 * mz; z0 = -.17 + dz; y0 = surf_y(full, x0, z0) + .01
                    o = tube(f'{name}.biyik{sg}{i}', [(sg * x0, y0, z0), (sg * (x0 + .24), y0 - .10, z0 + up * .7), (sg * (x0 + .52), y0 - .06, z0 + up * 1.05 - .05)], .0052, wm, taper=lambda t: 1 - .75 * t, res=2)
                    o.parent = s.root; s.whisk.append(o)
        s.parts = [s.skin, s.white, s.stripe, s.inner, s.nose]
        s.blink(0)
    def blink(s, v, squint=0.0):
        """v: 0 acik .. 1 kapali"""
        for lid in s.lids:
            for o in lid:
                op = 62 if o['up'] == 1 else 66
                a = op * (1 - v) - (6 if o['up'] == 1 else -2) * v
                if o['up'] == 1: a -= squint * 22
                o.rotation_euler = (math.radians(-a if o['up'] == 1 else a), math.radians(o['sg'] * 8 * (1 - v)), 0)
    def look(s, dx=0, dz=0, pupil=None):
        for e in s.eyes:
            e.rotation_euler = (math.radians(dz * 28), 0, math.radians(dx * 28))
            if pupil is not None: e['pupil'] = float(pupil)
    def say(s, op): s.open.hide_render = not op
    def take(s, i):
        for o in s.parts: set_take(o, i); o['take'] = float(i % 3) * .11
    def show(s, v):
        for o in [s.root, *s.root.children_recursive]: o.hide_render = not v
        if v: s.open.hide_render = True

class Cat:
    """oturan kedi; kok zeminde (z=0), yuzu -Y'ye bakar"""
    def __init__(s, name, P, C, parent=None, thin=0.0, vox=.02, hvox=.014, takes=TAKES, heads=None):
        s.root = empty(name, parent=parent); s.C = C; k = 1 - thin * .22
        body = union(ell((0, .22, .62), (.52 * k, .50, .60)), ell((0, .02, .98), (.40 * k, .34, .46)), k=.2)
        body = union(body, both(ell((.38 * k, .02, .34), (.27 * k, .40, .33))), k=.10)
        legs = both(union(cap((.165 * k, -.22, .95), (.17 * k, -.34, .16), .155 * k, .12 * k), ell((.175 * k, -.42, .10), (.145 * k, .19, .105)), k=.07))
        hind = both(ell((.44 * k, -.33, .09), (.135, .21, .095)))
        f = union(body, legs, hind, k=.055)
        toe = lambda x, y, z: chain([(x, y - .22, z - .06), (x, y - .20, z + .05), (x, y - .1, z + .10)], .013)
        for x in (.135 * k, .215 * k): f = sub(f, both(toe(x, -.42, .10)), k=.02)
        for x in (.40 * k, .48 * k): f = sub(f, both(toe(x, -.34, .09)), k=.02)
        f = inter(f, lambda p: -p[..., 2], k=.02); s.f = f
        def add(n, g, col, vox=vox, lo=(-.8, -.75, -.03), hi=(.8, .85, 1.5), **kw):
            o = mesh(f'{name}.{n}', g, lo, hi, vox, M.clay(col), takes=takes, **kw); o.parent = s.root; return o
        s.body = add('govde', f, C['fur'], lumps=.018, boil=.007, lfreq=2.4)
        bib = union(ell((0, -.36, .98), (.23 * k, .4, .34)), both(ell((.175 * k, -.48, .07), (.19, .25, .15))), k=.02)
        s.bib = add('onluk', raised(f, bib, .013, .025), C['white'], vox=vox * .8, hi=(.8, .1, 1.5), lumps=.005, boil=.004)
        sb = []
        for sg in (1, -1):
            for z, l in ((.95, .16), (.78, .2), (.60, .22), (.42, .2)):
                sb.append(cap((sg * .55 * k, -.18 + .1 * (1 - z), z), (sg * .50 * k, .28, z + .08), .035, .02))
            for z in (.30, .44): sb.append(cap((sg * .20 * k, -.42, z + .02), (sg * .42 * k, -.30, z + .06), .024, .015))
        s.st = add('govdeserit', raised(f, union(*sb), .013, .02), C['stripe'], vox=vox * .8, lumps=.004, boil=.004)
        s.neck = empty(name + '.boyun', (0, -.10, 1.62 - (1 - P['scale']) * .28), s.root)
        s.heads = [Head(f'{name}.h{i}', p, C, s.neck, vox=hvox, takes=takes) for i, p in enumerate(heads or [P])]
        s.head = s.heads[0]
        for h in s.heads[1:]: h.show(False)
        s.tail = tube(name + '.kuyruk', [(0, 0, 0)] * 6, .1, M.clay(C['fur']), parent=s.root); s.tail.scale = (1, 1, 1)
        s.tip = tube(name + '.kuyrukucu', [(0, 0, 0)] * 3, .1, M.clay(C['stripe']), parent=s.root)
        s.side = 1; s.k = k; s.set_tail(0)
        s.parts = [s.body, s.bib, s.st]
    def use(s, i):
        for j, h in enumerate(s.heads): h.show(j == i)
        s.head = s.heads[i]
    def set_tail(s, w, lift=0.0):
        g = s.side; x = .45 * s.k
        p = [(g * .25, .55, .16), (g * (x + .28), .50, .13), (g * (x + .42), .08, .12 + lift * .2), (g * (x + .26 + .05 * w), -.42, .12 + lift * .45),
             (g * (x - .10 + .14 * w), -.70, .12 + lift * .8 + .04 * w), (g * (x - .38 + .24 * w), -.76, .13 + lift + .10 * w)]
        set_tube(s.tail, p, .105 * (.75 + .25 * s.k), lambda t: 1 - .18 * t)
        a, b = Vec(p[-2]), Vec(p[-1]); d = b - a
        set_tube(s.tip, [tuple(a + d * .62), tuple(a + d * .9), tuple(b + d * .12)], .098 * (.75 + .25 * s.k), lambda t: 1.0 - .25 * t * t)
    def take(s, i, hi=None):
        for o in s.parts: set_take(o, i); o['take'] = float(i % 3) * .11
        s.head.take(i if hi is None else hi)
Vec = lambda p: np.array(p, float)
