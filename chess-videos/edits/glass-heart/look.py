"""From light groups to a picture: read the exr, denoise every group, mix, film curve."""
import ctypes
import os

import cv2
import numpy as np


def load(path):
    """multilayer exr -> dict of float32 pictures: 'Denoising Albedo', 'Denoising Normal', 'Combined_<group>' ..."""
    import OpenEXR
    out = {}
    for part in OpenEXR.File(str(path), separate_channels=True).parts:
        for k, c in part.channels.items():
            a, b = k.split(".")[-2:] if "." in k else (part.name().split(".")[-1], k)
            out.setdefault(a, {})[b] = np.asarray(c.pixels, np.float32)
    r = {}
    for a, d in out.items():
        if a == "Depth":
            r["z"] = next(iter(d.values()))
        for q in ("RGB", "XYZ"):
            if set(q) <= set(d):
                r[a] = np.stack([d[x] for x in q], -1)
    return r


def alpha(path):
    import OpenEXR
    for part in OpenEXR.File(str(path), separate_channels=True).parts:
        for k, c in part.channels.items():
            if k.endswith("Combined.A") or (k == "A" and "Combined" in part.name()):
                return np.asarray(c.pixels, np.float32)


def few_threads():
    """pyoidn takes all cores; nail this process to as many as we may use (GH_THREADS, 1 by default)"""
    n = int(os.environ.get("GH_THREADS", "1"))
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, set(cpus[-n:]))


def denoise(im, alb, nor):
    from pyoidn import denoise as d
    c = np.ascontiguousarray
    return np.maximum(d(c(im), albedo=c(np.clip(alb, 0, 1)), normal=c(nor), hdr=True), 0)


def aces(x):
    """ACES fitted (Hill), input linear sRGB"""
    a = np.array([[.59719, .35458, .04823], [.07600, .90834, .01566], [.02840, .13383, .83777]], np.float32)
    b = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]], np.float32)
    v = np.maximum(x, 0) @ a.T
    v = (v * (v + .0245786) - .000090537) / (v * (.983729 * v + .4329510) + .238081)
    return np.clip(v @ b.T, 0, 1)


def srgb(x):
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


def bloom(x, amount=1.0, thr=.9):
    h, w = x.shape[:2]
    hi = np.minimum(np.maximum(x - thr, 0), 12)
    out = np.zeros_like(x)
    for s, k in ((.0025, .22), (.008, .12), (.025, .07), (.07, .035)):
        f = max(1, int(s * h / 4))
        q = cv2.resize(hi, (max(8, w // f), max(8, h // f)), interpolation=cv2.INTER_AREA)
        q = cv2.GaussianBlur(q, (0, 0), max(.6, s * h / f))
        out += k * cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)
    return x + out * amount


def layers(path):
    """exr -> {group: denoised picture (half float), 'z': depth}"""
    r = load(path)
    al, no = r["Denoising Albedo"], r["Denoising Normal"]
    out = {k[9:]: denoise(v, al, no).astype(np.float16) for k, v in r.items() if k.startswith("Combined_") and v.max() > 0}
    out["z"] = np.minimum(r["z"], 6e4).astype(np.float16)
    return out


BITS = 6                                                 # of the mantissa: steps of 1.6 %, far below the grain; a full picture takes 6 MB instead of 30


def save(path, d):
    """small file: half floats with a short mantissa, difference to the left neighbour, zstd"""
    import json
    import zstandard
    head, body = [], []
    for k, v in d.items():
        if k == "at":
            head.append([k, "at", [int(x) for x in v], 0])
            continue
        if k != "z" and v.max() < 2e-5:
            continue
        s = 10 - BITS
        u = np.ascontiguousarray(v, np.float16).view(np.uint16).astype(np.uint32)
        r = ((u + (1 << (s - 1))) >> s).astype(np.int32)
        e = np.diff(r, axis=1, prepend=0)
        z = ((e << 1) ^ (e >> 31)).astype(np.uint16).reshape(-1).view(np.uint8).reshape(-1, 2)
        c = zstandard.ZstdCompressor(level=9).compress(z[:, 0].tobytes() + z[:, 1].tobytes())
        head.append([k, "h", list(v.shape), len(c)])
        body.append(c)
    h = json.dumps(head).encode()
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"GHL1" + len(h).to_bytes(4, "little") + h + b"".join(body))
    os.replace(tmp, path)


def read(path):
    """-> {name: float32 picture}; 'z2' (depth at half size) comes back as 'z'"""
    import json
    import zstandard
    b = open(path, "rb").read()
    if b[:2] == b"PK":                                   # older test renders
        with np.load(path) as f:
            return {k: f[k].astype(np.float32) for k in f.files}
    n = int.from_bytes(b[4:8], "little")
    o, out = 8 + n, {}
    for k, t, sh, m in json.loads(b[8:8 + n]):
        if t == "at":
            out[k] = np.array(sh)
            continue
        q = np.frombuffer(zstandard.ZstdDecompressor().decompress(b[o:o + m]), np.uint8).reshape(2, -1)
        o += m
        z = (q[0].astype(np.uint16) | q[1].astype(np.uint16) << 8).reshape(sh).astype(np.int32)
        r = np.cumsum((z >> 1) ^ -(z & 1), axis=1)
        out[k] = (r << (10 - BITS)).astype(np.uint16).view(np.float16).astype(np.float32)
    if "z2" in out:
        out["z"] = np.repeat(np.repeat(out.pop("z2"), 2, 0), 2, 1)[:out["key"].shape[0], :out["key"].shape[1]]
    return out
