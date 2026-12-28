"""From the rendered light to the picture: air, glow, dust, film curve, black and white except for green and gold."""
import cv2
import numpy as np

import plan3d as P


def load(path):
    import OpenEXR
    c = {}
    for q in OpenEXR.File(str(path), separate_channels=True).parts:
        for n, v in q.channels.items():
            c[".".join(n.split(".")[-2:])] = np.asarray(v.pixels, np.float32)
    im = np.stack([c["Combined." + k] for k in "RGB"], -1)
    z = next(v for n, v in c.items() if n.startswith("Depth"))
    return im, np.minimum(z, 60)


def project(p, cam, w, h):
    """world -> pixel, depth"""
    eye, to, fov, _ = cam
    f = np.asarray(to, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = np.asarray(p, float) - eye
    z = d @ f
    k = h / 2 / np.tan(np.radians(fov) / 2)
    return np.stack([w / 2 + d @ r / z * k, h / 2 - d @ u / z * k], -1), z, k


def blur(x, s, f):
    h, w = x.shape[:2]
    q = cv2.resize(x, (max(4, w // f), max(4, h // f)), interpolation=cv2.INTER_AREA) if f > 1 else x
    q = cv2.GaussianBlur(q, (0, 0), s / f)
    return cv2.resize(q, (w, h), interpolation=cv2.INTER_CUBIC) if f > 1 else q


_r = np.random.default_rng(3)
_D = _r.uniform([-4, -5, 0], [4, 5, 3.2], (1500, 3))
_V = _r.normal(0, .035, (1500, 3)) + [.02, -.01, .012]
_S = _r.uniform(.3, 1, 1500) ** 3


def grade(im, z, t, cam=None, seed=0):
    cam = cam or P.camera(t)
    h, w = im.shape[:2]
    s = h / 1920
    # only green and gold keep a colour
    m = im.mean(2, keepdims=True)
    sat = (im.max(2, keepdims=True) - im.min(2, keepdims=True)) / np.maximum(1e-4, im.max(2, keepdims=True))
    im = m + (im - m) * np.clip((sat - .06) / .14, 0, 1)
    # air: thin haze that catches the light of the follow spot and of the back light
    far = 1 - np.exp(-np.maximum(0, cv2.GaussianBlur(np.minimum(z, 16), (0, 0), 5 * s) - 2.0) / 16)      # soft: the depth of blurred edges is noisy
    b = P.world(t, (0, 0, .9))
    (px, py), _, k = project(b, cam, w, h)
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    c = np.exp(-((X - px) / (330 * s + (h - Y) * .05)) ** 2 - np.maximum(0, (py - Y)) / (1000 * s) - np.maximum(0, Y - py) / (420 * s))
    n = np.zeros((24, 14), np.float32)
    rr = np.random.default_rng(1)
    n = cv2.resize(rr.random((18, 10), np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * .6 + cv2.resize(rr.random((44, 25), np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * .4
    hz = project([b[0], 7.5, .9], cam, w, h)[0][1]              # it lies low over the far end of the board, so that the black pieces stand dark in front of it
    low = np.exp(-(np.maximum(0, hz - Y) / (230 * s)) ** 1.5) * np.exp(-np.maximum(0, Y - hz) / (260 * s))
    haze = far * (.0040 + .014 * c + .062 * low) * (.60 + .8 * n)
    im = im * (1 - .30 * far[..., None]) + haze[..., None]
    # glow of the threads and of the gold
    hi = np.minimum(im, 9.0)
    v = hi.max(2, keepdims=True)
    gr = np.clip((im[..., 1:2] - im[..., :1]) / np.maximum(1e-3, v), 0, .5) * 2      # the threads glow more than the gold
    hi = hi * np.clip((v - .45) / .8, 0, 1) * (.45 + .55 * gr)
    g = sum(a * blur(hi, r * s, f) for a, r, f in ((.30, 3.0, 1), (.26, 9, 2), (.26, 26, 6), (.22, 75, 16), (.13, 190, 32)))
    im = im + g * .95
    # dust in the light
    p = _D + _V * t + .05 * np.sin(np.arange(1500)[:, None] * [1.0, 2.0, 3.0] + t * .8)
    q, d, _ = project(p, cam, w, h)
    lum = cv2.resize(blur(im, 60 * s, 12).mean(2), (w, h))
    dust = np.zeros((h, w), np.float32)
    for (x, y), dd, sz in zip(q, d, _S):
        if dd < 1.2 or not (0 <= x < w - 1 and 0 <= y < h - 1) or z[int(y), int(x)] < dd:
            continue
        foc = abs(dd - cam[3]) / dd * 34 * s
        rad = max(.7 * s, .5 * s + foc * .5)
        cv2.circle(dust, (int(x * 16), int(y * 16)), int(rad * 16), float(sz * min(1, 3.2 * s * s / rad ** 2) * 1.0), -1, cv2.LINE_AA, 4)
    dust = cv2.GaussianBlur(dust, (0, 0), .8 * s + .3)
    im = im + (dust * np.clip(lum * 3.0, .015, .55))[..., None] * .55
    # lens: vignette, calm dark top for the words
    vg = 1 - .55 * (((X - w / 2) / (w * .80)) ** 2 + ((Y - h * .56) / (h * .66)) ** 2)
    im = im * np.clip(vg, .12, 1)[..., None]
    x = im * 1.30
    a = np.array([[.59719, .35458, .04823], [.07600, .90834, .01566], [.02840, .13383, .83777]], np.float32)
    e = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]], np.float32)
    x = np.maximum(x, 0) @ a.T
    x = (x * (x + .0245786) - .000090537) / (x * (.983729 * x + .4329510) + .238081)
    x = np.clip(x @ e.T, 0, 1)
    x = np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
    g = np.random.default_rng(seed + 11).normal(0, 1, (h, w)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), .7) * 1.6
    x = x + (g * .011 * (.4 + 1.2 * np.sqrt(np.clip(x.mean(2), 0, 1)) * (1 - x.mean(2))))[..., None]
    return (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)


if __name__ == "__main__":                               # comp3d.py NAME ...   -> stills/NAME.png
    import json
    import sys
    if sys.argv[1] == "film":                            # comp3d.py film SET OUT.mp4 width height crf [first last]: grades and codes; the light is scaled up before the grade
        import subprocess
        d, out, w, h, crf = P.BUILD / sys.argv[2], sys.argv[3], *map(int, sys.argv[4:7])
        n = [int(v) for v in sys.argv[7:9]] or [0, P.NF]
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(P.FPS), "-i", "-", "-threads", "2", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                               "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        for i in range(*n):
            im, z = load(d / f"{i:04d}.exr")
            if im.shape[0] != h:
                im = np.maximum(np.expm1(cv2.resize(np.log1p(im * 4), (w, h), interpolation=cv2.INTER_LANCZOS4)) / 4, 0)
                z = cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR)
            ff.stdin.write(grade(im, z, i / P.FPS, seed=i).tobytes())
        ff.stdin.close()
        sys.exit(ff.wait())
    for n in sys.argv[1:]:
        f = P.BUILD / "tmp" / n
        q = json.loads(f.with_suffix(".json").read_text())
        c = q["cam"] and (np.array(q["cam"][:3]), np.array(q["cam"][3:6]), q["cam"][6], q["cam"][7])
        cv2.imwrite(str(P.BUILD / "stills" / f"{n}.png"), grade(*load(f.with_suffix(".exr")), q["t"], c)[..., ::-1])
