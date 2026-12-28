#!/usr/bin/env python3
"""Render a lesson script to MP4.

  .venv/bin/python tools/render.py scripts/00-demo.json            # -> out/00-demo.mp4 (1080x1920, 30 fps)
  .venv/bin/python tools/render.py scripts/00-demo.json --draft    # -> out/00-demo_draft.mp4 (540x960, 15 fps)
  .venv/bin/python tools/render.py scripts/00-demo.json --frames 1.5,7,12.25   # stills -> build/frames/
  .venv/bin/python tools/render.py scripts/00-demo.json --frames beats         # one still per beat (mid-beat)
  options: --voice fettah|fahrettin  --speed 1.1  --out path.mp4
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import audio, pipeline, render, tts  # noqa: E402
from engine.script import ScriptError  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--draft", action="store_true", help="fast 540x960 @15fps preview")
    ap.add_argument("--frames", help="comma separated times in seconds, or 'beats'")
    ap.add_argument("--voice", help="TTS voice name (default: script 'voice' or engine default)")
    ap.add_argument("--speed", type=float, help="TTS speaking rate (default 1.1)")
    ap.add_argument("--pitch", type=float, help="voice pitch shift in semitones, e.g. -3 for a deeper voice")
    ap.add_argument("--tempo", type=float, help="extra time-stretch of the voice after synthesis (<1 = slower)")
    ap.add_argument("--no-voice", action="store_true",
                    help="leave the narration out of the audio (timing + mouth unchanged, sound effects kept)")
    ap.add_argument("--out")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("CHESS_RENDER_THREADS", "0")),
                    help="x264 threads (0=auto/all cores). With several renders at once use 2 (see README)")
    a = ap.parse_args()

    spec = None
    if a.voice or a.speed or a.pitch or a.tempo:
        spec = {}
        if a.voice:
            spec["voice"] = a.voice
        if a.speed:
            spec["speed"] = a.speed
        if a.pitch:
            spec["pitch"] = a.pitch
        if a.tempo:
            spec["tempo"] = a.tempo
    t0 = time.time()
    try:
        tl = pipeline.prepare(a.script, spec)
    except ScriptError as e:
        print(f"SCRIPT ERROR:\n{e}", file=sys.stderr)
        sys.exit(2)
    sid = tl.script["id"]
    print(f"[{sid}] {len(tl.beats)} beats, {tl.duration:.1f}s (tts {time.time() - t0:.1f}s)")
    if a.frames:
        if a.frames == "beats":
            times = [round((b.t0 + b.t1) / 2, 2) for b in tl.beats]
        else:
            times = [float(x) for x in a.frames.split(",")]
        voice = audio.build_voice(tl)
        paths = render.render_stills(tl, times, ROOT / "build" / "frames", 0.5 if a.draft else 1.0, 30, voice)
        for p in paths:
            print(p)
        return
    out = Path(a.out) if a.out else ROOT / "out" / (f"{sid}_draft.mp4" if a.draft else f"{sid}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    st = render.render_video(tl, out, scale=0.5 if a.draft else 1.0, fps=15 if a.draft else 30,
                             draft=a.draft, threads=a.threads,
                             include_voice=not (a.no_voice or tts.is_muted(tl.script.get("voice"))))
    mb = out.stat().st_size / 1e6
    print(f"[{sid}] wrote {out} ({mb:.1f} MB) in {st['wall']:.1f}s wall "
          f"= {st['wall'] / tl.duration * 60:.0f}s per minute of video")


if __name__ == "__main__":
    main()
