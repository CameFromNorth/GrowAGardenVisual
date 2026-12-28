#!/usr/bin/env python3
"""Export the presenter avatar frames and the review sheet.

The art itself lives in engine/avatar.py (parametric 64x64 pixel art, original character).
This tool writes:
  assets/avatar/<expression>[_talk_mid|_talk|_blink|_down].png   (64x64 art scaled x3, for reference)
  build/avatar_candidates.png  - every expression at tile size (182 px) and phone size (~60 px),
                                 talk / blink / gaze variants, and an 8-frame strip of a real
                                 transition taken from the director plan of a script.
  .venv/bin/python tools/make_avatar.py [--script scripts/06-lasker-thomas.json]
"""
import argparse
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import avatar as A  # noqa: E402

EXPRS = ["neutral", "thinking", "surprised", "wince", "worried", "smirk", "happy", "wink"]


def font(sz):
    try:
        return ImageFont.truetype(str(ROOT / "assets/fonts/Poppins-SemiBold.ttf"), sz)
    except Exception:
        return None


def export_pngs():
    out = ROOT / "assets" / "avatar"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    for e in EXPRS:
        for suffix, args in (("", (0, "open", "center")), ("_talk_mid", (1, "open", "center")),
                             ("_talk", (2, "open", "center")), ("_blink", (0, "blink", "center")),
                             ("_down", (0, "open", "down"))):
            A.frame_rgba(e, *args).resize((192, 192), Image.NEAREST).save(out / f"{e}{suffix}.png")


def transition_strip(script):
    from engine import audio, director, pipeline
    tl = pipeline.prepare(script, strict=False)
    fps = 30
    n = int(math.ceil(tl.duration * fps))
    env = audio.mouth_envelope(audio.build_voice(tl), fps, n)
    faces = director.plan(tl, fps, n, audio.mouth_levels_calm(env, fps))
    # first expression change from neutral to something else
    k = next(k for k in range(1, n) if faces[k].expr != faces[k - 1].expr and faces[k - 1].expr == "neutral")
    frames = []
    for j in range(k - 2, k + 6):
        f = faces[j]
        img = A.tile(f.expr, f.level, f.state, f.gaze)
        if f.blend_from is not None and f.blend < 1:
            img = Image.blend(A.tile(*f.blend_from), img, f.blend)
        frames.append((j, f, img))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default=str(ROOT / "scripts" / "06-lasker-thomas.json"))
    a = ap.parse_args()
    export_pngs()
    W = 200
    sheet = Image.new("RGB", (W * 8 + 20, 1020), (13, 17, 23))
    d = ImageDraw.Draw(sheet)
    f16, f13 = font(16), font(13)
    d.text((10, 6), "Expressions at on-screen tile size (182 px in the 1080x1920 frame)", fill="white", font=f16)
    for i, e in enumerate(EXPRS):
        t = A.tile(e)
        sheet.paste(t, (10 + i * W, 30), t)
        d.text((10 + i * W, 214), e, fill=(255, 220, 120), font=f16)
    d.text((10, 244), "Same at phone size (~60 px, the size a viewer actually sees):", fill="white", font=f16)
    for i, e in enumerate(EXPRS):
        t = A.tile(e).resize((60, 60), Image.LANCZOS)
        sheet.paste(t, (10 + i * W, 270), t)
    d.text((10, 344), "Variants: talk half / talk open / blink / glance down at the board / thinking (eyes up) / "
                      "happy talking / surprised talking / smirk talking", fill="white", font=f16)
    var = [("neutral", 1, "open", "center"), ("neutral", 2, "open", "center"), ("neutral", 0, "blink", "center"),
           ("neutral", 0, "open", "down"), ("thinking", 0, "open", "up"), ("happy", 2, "open", "center"),
           ("surprised", 2, "open", "center"), ("smirk", 1, "open", "center")]
    for i, v in enumerate(var):
        t = A.tile(*v)
        sheet.paste(t, (10 + i * W, 370), t)
    try:
        frames = transition_strip(a.script)
        d.text((10, 570), f"Real transition from the director plan of {Path(a.script).stem} "
                          f"(30 fps, consecutive frames; 2 in-between frames, then the new face holds >= 0.7 s)",
               fill="white", font=f16)
        for i, (j, f, img) in enumerate(frames):
            sheet.paste(img, (10 + i * W, 596), img)
            lab = f"frame {j}: {f.expr}" + (f" (blend {f.blend:.2f})" if f.blend_from and f.blend < 1 else "")
            d.text((10 + i * W, 782), lab, fill=(255, 220, 120), font=f13)
    except Exception as ex:  # pragma: no cover
        d.text((10, 570), f"(transition strip unavailable: {ex})", fill="white", font=f16)
    sheet.save(ROOT / "build" / "avatar_candidates.png")
    print(ROOT / "build" / "avatar_candidates.png")


if __name__ == "__main__":
    main()
