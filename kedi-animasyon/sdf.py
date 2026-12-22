"""Kilden modelleme: mesafe alanlari (SDF) -> marching cubes -> Blender mesh."""
import numpy as np, bpy, zlib
from skimage.measure import marching_cubes

def V(*a): return np.array(a, np.float32)

def ell(c, r, rot=None):
    c = V(*c); r = V(*(r if hasattr(r, '__len__') else (r, r, r)))
    def f(p):
        q = p - c
        if rot is not None: q = q @ rot
        k0 = np.linalg.norm(q / r, axis=-1); k1 = np.linalg.norm(q / (r * r), axis=-1) + 1e-6
        return np.where(k0 < 1e-3, -r.min(), k0 * (k0 - 1) / k1)
    return f

def cap(a, b, ra, rb=None):
    a = V(*a); b = V(*b); rb = ra if rb is None else rb; ab = b - a; L = float(ab @ ab) + 1e-9
    def f(p):
        t = np.clip(((p - a) @ ab) / L, 0, 1)
        return np.linalg.norm(p - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)
    return f

def chain(pts, r0, r1=None, taper=None):
    n = len(pts) - 1; r1 = r0 if r1 is None else r1
    rr = [taper(i / n) if taper else r0 + (r1 - r0) * i / n for i in range(n + 1)]
    return union(*[cap(pts[i], pts[i + 1], rr[i], rr[i + 1]) for i in range(n)], k=0.0)

def box(c, h, r=0.03, rot=None):
    c = V(*c); h = V(*h) - r
    def f(p):
        q = p - c
        if rot is not None: q = q @ rot
        q = np.abs(q) - h
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r
    return f

def cyl(c, rad, h, r=0.02):
    """dik silindir (z ekseni)"""
    c = V(*c)
    def f(p):
        q = p - c
        d = np.stack([np.hypot(q[..., 0], q[..., 1]) - rad + r, np.abs(q[..., 2]) - h + r], -1)
        return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0) - r
    return f

def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25

def union(*fs, k=0.0):
    def f(p):
        d = fs[0](p)
        for g in fs[1:]: d = smin(d, g(p), k)
        return d
    return f

def sub(a, b, k=0.0): return lambda p: -smin(-a(p), b(p), k)
def inter(a, b, k=0.0): return lambda p: -smin(-a(p), -b(p), k)
def grow(a, r): return lambda p: a(p) - r
def raised(base, region, h=0.015, k=0.03):
    """yuzeye yapistirilmis ince kil tabakasi"""
    return lambda p: -smin(-(base(p) - h), -region(p), k)
def mirror(f): return lambda p: f(p * V(-1, 1, 1))
def both(f, k=0.0): return union(f, mirror(f), k=k)
def front(strokes, ymax=0.0):
    """xz duzleminde cizilen seritleri on yuzeye izdusur"""
    segs = []
    for s in strokes:
        pts, r0, r1 = s
        n = len(pts) - 1
        for i in range(n):
            ra = r0 + (r1 - r0) * i / n; rb = r0 + (r1 - r0) * (i + 1) / n
            segs.append((V(*pts[i]), V(*pts[i + 1]), ra, rb))
    def f(p):
        q = p[..., [0, 2]]; d = np.full(p.shape[:-1], 9., np.float32)
        for a, b, ra, rb in segs:
            ab = b - a; t = np.clip(((q - a) @ ab) / (ab @ ab + 1e-9), 0, 1)
            d = np.minimum(d, np.linalg.norm(q - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t))
        return np.maximum(d, p[..., 1] - ymax)
    return f

def lump(p, seed, freq=3.0, n=10):
    r = np.random.default_rng(seed); out = np.zeros(p.shape[:-1], np.float32)
    for i in range(n):
        d = r.normal(size=3); d /= np.linalg.norm(d); fr = freq * r.uniform(.5, 2.2)
        out += np.sin((p @ d.astype(np.float32)) * fr * 2 + r.uniform(0, 6.28)) / (fr / freq + .3)
    return out / n * 1.4

def surf_y(f, x, z, y0=-2., y1=0.6, n=400):
    """onden bakinca (x,z) noktasindaki yuzey derinligi"""
    ys = np.linspace(y0, y1, n, dtype=np.float32)
    d = f(np.stack([np.full(n, x), ys, np.full(n, z)], -1).astype(np.float32))
    i = np.argmax(d < 0)
    return float(ys[i]) if d[i] < 0 else y1

TAKES = 3
def mesh(name, f, lo, hi, vox, mat, lumps=0.012, lfreq=3.0, boil=0.004, seed=None, takes=TAKES):
    lo = V(*lo); hi = V(*hi); seed = seed if seed is not None else zlib.crc32(name.split('.')[0].encode()) % 9999
    ax = [np.arange(lo[i], hi[i] + vox, vox, dtype=np.float32) for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing='ij'), -1)
    D = f(P)
    if lumps: D = D + lumps * lump(P, seed, lfreq)
    D = np.pad(D, 1, constant_values=1.0)
    v, fc, nrm, _ = marching_cubes(D, 0.0, spacing=(vox,) * 3)
    v = v + lo - vox
    fc = fc[:, ::-1]
    v = v.astype(np.float32); nrm = nrm.astype(np.float32)
    ms = []
    for t in range(takes):
        co = v + nrm * (boil * lump(v, seed + 77 * (t + 1), lfreq * 1.3))[:, None] if boil and t else v
        me = bpy.data.meshes.new(f'{name}_t{t}')
        me.vertices.add(len(v)); me.vertices.foreach_set('co', co.ravel())
        me.loops.add(fc.size); me.loops.foreach_set('vertex_index', fc.ravel().astype(np.int32))
        me.polygons.add(len(fc)); me.polygons.foreach_set('loop_start', np.arange(0, fc.size, 3, dtype=np.int32))
        me.update(calc_edges=True); me.shade_smooth()
        me.materials.append(mat); ms.append(me)
    ob = bpy.data.objects.new(name, ms[0]); ob['takes'] = [m.name for m in ms]
    bpy.context.collection.objects.link(ob)
    return ob

def set_take(ob, i):
    if 'takes' in ob:
        n = list(ob['takes']); ob.data = bpy.data.meshes[n[i % len(n)]]
