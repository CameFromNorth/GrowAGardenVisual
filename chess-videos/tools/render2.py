#!/usr/bin/env python3
"""Render a Stil 2 shot script.

  .venv/bin/python tools/render2.py scripts2/demo-philidor.json                 # square + vertical
  .venv/bin/python tools/render2.py scripts2/x.json --format square --draft     # quick 540p, no motion blur
  .venv/bin/python tools/render2.py scripts2/x.json --frames 3.2,7.5            # stills -> build/style2/frames/
  .venv/bin/python tools/render2.py scripts2/x.json --no-audio | --sfx-only
  .venv/bin/python tools/render2.py --auto content/plan.json --slug philidor-mirasi   # auto-director
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from engine2 import timeline as T  # noqa: E402

FORMATS = {"square": (1080, 1080), "vertical": (1080, 1920)}

_R = None


def _init(script, W, H, fps, grain, mblur):
    global _R
    import cv2
    cv2.setNumThreads(1)
    from engine2.render import Renderer
    tl = T.compile_script(script, fps)
    _R = Renderer(tl, W, H, grain=grain, mblur=mblur)


def _frame(i):
    return i, _R.frame(i).tobytes()


def render_video(script: dict, out: Path, W: int, H: int, fps: int, audio: str, draft: bool, workers: int):
    tl = T.compile_script(script, fps)
    n = int(round(tl.duration * fps))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial.mp4")
    wav = None
    if audio != "none":
        from engine2 import audio as A
        wav = out.with_suffix(".wav")
        stats = A.build(tl, wav, mode=audio)
        print(f"  audio: {stats}")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
           "-i", "-"]
    if wav:
        cmd += ["-i", str(wav)]
    cmd += ["-c:v", "libx264", "-preset", "slow" if not draft else "veryfast", "-crf", "21" if not draft else "23",
            "-pix_fmt", "yuv420p", "-tune", "film", "-movflags", "+faststart"]
    if wav:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [str(tmp)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    grain = not draft
    with mp.Pool(workers, initializer=_init, initargs=(script, W, H, fps, grain, not draft)) as pool:
        for k, (i, buf) in enumerate(pool.imap(_frame, range(n), chunksize=2)):
            p.stdin.write(buf)
            if k % 60 == 0:
                el = time.time() - t0
                print(f"  frame {k}/{n}  {el:.0f}s  ({(k + 1) / max(el, 1e-3):.1f} fps)", flush=True)
    p.stdin.close()
    if p.wait() != 0:
        raise SystemExit("ffmpeg failed")
    tmp.replace(out)
    if wav and wav.exists():
        wav.unlink()
    el = time.time() - t0
    print(f"  -> {out}  {n} frames in {el:.0f}s ({n / el:.2f} fps, {el / tl.duration:.1f}x realtime)")
    return el


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script", nargs="?")
    ap.add_argument("--format", default="both", choices=["square", "vertical", "both"])
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--draft", action="store_true", help="half resolution, no motion blur / grain")
    ap.add_argument("--frames", help="comma separated seconds -> PNG stills")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--sfx-only", action="store_true", help="sound effects without the drone/pulse bed")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", help="output dir (default out2/)")
    ap.add_argument("--auto", help="plan.json for the auto-director")
    ap.add_argument("--slug")
    ap.add_argument("--skip-check", action="store_true", help="skip the Stockfish truth check")
    ap.add_argument("--remux-audio", action="store_true", help="rebuild only the audio of existing out2 videos")
    a = ap.parse_args()

    if a.auto:
        from engine2 import director
        script = director.from_plan(a.auto, a.slug)
        sp = ROOT / "scripts2" / f"auto-{a.slug}.json"
        from engine2 import jsonfmt
        sp.write_text(jsonfmt.dumps(script))
        print(f"auto-director wrote {sp}")
    else:
        sp = Path(a.script)
        script = T.load(sp)
    sid = script.get("id", sp.stem)
    if not a.frames and not a.skip_check:
        from engine2 import validate
        errs, _ = validate.check(T.compile_script(script, a.fps))
        if errs:
            for e in errs:
                print("ERR", e)
            raise SystemExit("chess-truth check failed (tools/validate2.py -v for details; --skip-check to force)")
    fmts = ["square", "vertical"] if a.format == "both" else [a.format]
    audio = "none" if a.no_audio else ("sfx" if a.sfx_only else "full")
    outdir = Path(a.out) if a.out else ROOT / "out2"

    if a.remux_audio:
        # rebuild only the sound track and swap it into the already rendered videos
        from engine2 import audio as A
        tl = T.compile_script(script, a.fps)
        for f in fmts:
            W, H = FORMATS[f]
            vid = outdir / f"{sid}_{W}x{H}.mp4"
            if not vid.exists():
                continue
            wav = vid.with_suffix(".wav")
            print(f"  audio: {A.build(tl, wav, mode=audio)}")
            tmp = vid.with_suffix(".remux.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(vid), "-i", str(wav), "-map", "0:v", "-map", "1:a",
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                            str(tmp)], check=True)
            tmp.replace(vid)
            wav.unlink()
            print(f"  remuxed {vid}")
        return

    if a.frames:
        tl = T.compile_script(script, a.fps)
        from engine2.render import Renderer
        fd = ROOT / "build" / "style2" / "frames"
        fd.mkdir(parents=True, exist_ok=True)
        for f in fmts:
            W, H = FORMATS[f]
            if a.draft:
                W, H = W // 2, H // 2
            R = Renderer(tl, W, H, grain=not a.draft, mblur=not a.draft)
            for s in a.frames.split(","):
                fi = int(round(float(s) * a.fps))
                img = R.frame(fi)
                pth = fd / f"{sid}_{f}_{float(s):06.2f}.png"
                Image.fromarray(img).save(pth)
                print(pth)
        return

    for f in fmts:
        W, H = FORMATS[f]
        if a.draft:
            W, H = W // 2, H // 2
        out = outdir / (f"{sid}_{W}x{H}" + ("_draft" if a.draft else "") + ".mp4")
        print(f"render {sid} {f} {W}x{H}@{a.fps} audio={audio}")
        render_video(script, out, W, H, a.fps, audio, a.draft, a.workers)


if __name__ == "__main__":
    main()
