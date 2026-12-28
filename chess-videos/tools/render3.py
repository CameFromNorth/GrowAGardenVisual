#!/usr/bin/env python3
"""Render a Stil 3 script to MP4 (validates first; refuses to render on errors).

  .venv/bin/python tools/render3.py scripts3/<id>.json             # -> out3/<id>.mp4 (1080x1920, 30 fps, no voice)
  .venv/bin/python tools/render3.py scripts3/<id>.json --voice     # with the Piper TTS narration (-14 LUFS)
  .venv/bin/python tools/render3.py scripts3/<id>.json --draft     # -> out3/<id>_draft.mp4 (540x960, 15 fps)
  .venv/bin/python tools/render3.py scripts3/<id>.json --frames beats|1.5,7,12   # stills -> build/style3/frames/
  options: --workers N (parallel segments, default 4)  --threads N (x264 threads per segment, default 1)
           --crf 20  --preset medium  --no-engine (skip Stockfish claim checks)  --tts-voice fettah --speed 1.1
Default audio = subtle SFX only (~ -24 LUFS); timing always follows the cached TTS of each beat's `say`
(exactly like Stil 1 --no-voice), so the owner can record his own voice over the captions.
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine3 import audio, pipeline, render  # noqa: E402
from engine3.script import ScriptError  # noqa: E402
from engine3.validate import validate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--voice", action="store_true", help="include the TTS narration")
    ap.add_argument("--tts-voice", help="Piper voice for timing/narration (default: script 'voice' or fettah)")
    ap.add_argument("--speed", type=float)
    ap.add_argument("--frames")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CHESS3_WORKERS", "0")))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--no-engine", action="store_true")
    ap.add_argument("--force", action="store_true", help="render even if validation fails (never for publishing)")
    a = ap.parse_args()
    spec = None
    if a.tts_voice or a.speed:
        spec = {k: v for k, v in (("voice", a.tts_voice), ("speed", a.speed)) if v}
    t0 = time.time()
    try:
        tl = pipeline.prepare(a.script, spec, strict=False)
    except ScriptError as e:
        print(f"SCRIPT ERROR:\n{e}", file=sys.stderr)
        sys.exit(2)
    errors, warnings = validate(tl, use_engine=not a.no_engine)
    for w in warnings:
        print("WARN ", w)
    if errors:
        for e in errors:
            print("ERROR", e, file=sys.stderr)
        if not a.force:
            print("validation failed - not rendering (see tools/validate3.py)", file=sys.stderr)
            sys.exit(1)
    sid = tl.script["id"]
    print(f"[{sid}] {len(tl.beats)} beats, {tl.duration:.2f}s (prepare {time.time() - t0:.1f}s)")
    scale = 0.5 if a.draft else 1.0
    fps = 15 if a.draft else 30
    if a.frames:
        if a.frames == "beats":
            times = [round(b.t1 - 0.15, 2) for b in tl.beats]
        else:
            times = [float(x) for x in a.frames.split(",")]
        for p in render.render_stills(tl, times, ROOT / "build" / "style3" / "frames", scale, fps):
            print(p)
        return
    out = Path(a.out) if a.out else ROOT / "out3" / (f"{sid}_draft.mp4" if a.draft else f"{sid}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = ROOT / "build" / "work" / f"r3_{sid}_{os.getpid()}"
    wav = audio.master(tl, work, include_voice=a.voice)
    st = render.render_video(tl, out, wav, scale, fps, workers=a.workers, crf=a.crf, preset=a.preset,
                             threads=a.threads)
    for f in work.iterdir():
        f.unlink()
    work.rmdir()
    print(f"[{sid}] wrote {out} ({out.stat().st_size / 1e6:.1f} MB): {st['frames']} frames in {st['wall']:.1f}s "
          f"= {st['fps']:.1f} fps")


if __name__ == "__main__":
    main()
