#!/usr/bin/env python3
"""Cut video clips and pictures to a prepared song: every cut lands on a beat, output is 9:16.

    python3 beat_cut.py --grid music_in/prep/song_grid.json clips/*.mp4 --out out/private/edit.mp4

Reads the grid written by prep_song.py and the cut audio next to it. Cuts every --before beats
during the build-up and every --after beats from the main hit on, so the hit itself is always a
cut. Clips are used in the order given and repeat if there are fewer clips than cuts.

Needs only ffmpeg. Output: 1080x1920, H.264 + AAC, ready for TikTok / Shorts / Reels.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

W, H = 1080, 1920
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def probe_duration(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        sys.exit(f"ffprobe could not read {path}")


def cut_frames(grid: dict, fps: int, before: int, after: int, min_len: float) -> list[int]:
    """Frame numbers where a new shot starts (0 first, total frame count last)."""
    beats = grid["beats"]
    length = grid["clip"]["length"]
    drop = grid["drop"]["clip_time"] if grid["drop"]["in_clip"] else None
    if drop is None:
        times = beats[::before]
    else:
        di = min(range(len(beats)), key=lambda i: abs(beats[i] - drop))
        pre = beats[di % before:di:before]          # counted back from the hit, so the hit is a cut
        times = pre + beats[di::after]
    total = round(length * fps)
    # the last shot must not be a sliver: if less than 3/4 of a beat is left, the previous shot runs to the end
    tail = max(round(min_len * fps), round(0.75 * grid["beat_period"] * fps))
    frames = [0]
    for t in times:
        f = round(t * fps)
        if f - frames[-1] >= round(min_len * fps) and total - f >= tail:
            frames.append(f)
    frames.append(total)
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", type=Path, help="video clips and/or pictures, in playing order")
    ap.add_argument("--grid", type=Path, required=True, help="<name>_grid.json from prep_song.py")
    ap.add_argument("--audio", type=Path, help="cut audio (default: the wav named in the grid)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--before", type=int, default=2, help="beats per shot before the main hit (default 2)")
    ap.add_argument("--after", type=int, default=1, help="beats per shot from the main hit on (default 1)")
    ap.add_argument("--min-shot", type=float, default=0.2, help="shortest shot in seconds")
    ap.add_argument("--flash", type=float, default=0.7, help="white flash on the main hit, 0 = off, max 0.9")
    ap.add_argument("--fit", choices=["cover", "contain"], default="cover",
                    help="cover = fill the frame and crop the sides, contain = whole picture on black")
    ap.add_argument("--silent", action="store_true", help="no audio: add the sound in the app when posting")
    ap.add_argument("--dry-run", action="store_true", help="print the shot list, render nothing")
    a = ap.parse_args()

    grid = json.loads(a.grid.read_text())
    for c in a.clips:
        if not c.is_file():
            sys.exit(f"{c}: no such file")
    audio = a.audio
    if not a.silent and audio is None:
        if "audio" not in grid:
            sys.exit("the grid has no cut audio (prep_song.py was run with --analyse-only); pass --audio or --silent")
        audio = a.grid.parent / grid["audio"]["wav"]
    if not a.silent and not audio.is_file():
        sys.exit(f"{audio}: cut audio not found")

    fps = a.fps
    frames = cut_frames(grid, fps, a.before, a.after, a.min_shot)
    shots = [(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
    total = frames[-1]

    # each clip keeps playing from where its last shot ended, and wraps around when it runs out
    durs = {c: (None if c.suffix.lower() in IMAGE_EXT else probe_duration(c)) for c in set(a.clips)}
    pos = {c: 0.0 for c in durs}
    plan = []
    for k, (f0, f1) in enumerate(shots):
        c = a.clips[k % len(a.clips)]
        need = (f1 - f0) / fps
        if durs[c] is None:
            ss = None
        else:
            if durs[c] < need + 0.05:
                sys.exit(f"{c} is {durs[c]:.2f}s, shorter than a {need:.2f}s shot: use a longer clip or more cuts")
            if pos[c] + need > durs[c] - 0.05:
                pos[c] = 0.0
            ss = pos[c]
            pos[c] += need
        plan.append({"shot": k + 1, "start": round(f0 / fps, 3), "end": round(f1 / fps, 3),
                     "frames": f1 - f0, "clip": str(c), "from": None if ss is None else round(ss, 3)})

    drop = grid["drop"]["clip_time"] if grid["drop"]["in_clip"] else None
    print(f"{len(plan)} shots, {total / fps:.2f}s at {fps} fps, {grid['bpm']} bpm"
          + (f", main hit at {drop:.2f}s" if drop is not None else ", no main hit in the cut"))
    for p in plan:
        mark = "  <- main hit" if drop is not None and abs(p["start"] - drop) < 0.5 / fps + 1e-6 else ""
        print(f"  {p['shot']:>3}  {p['start']:>6.2f}-{p['end']:<6.2f}  {Path(p['clip']).name}"
              + ("" if p["from"] is None else f" @{p['from']:.2f}s") + mark)
    if a.dry_run:
        return

    cmd = ["ffmpeg", "-v", "error", "-y"]
    for p in plan:
        need = p["frames"] / fps
        if p["from"] is None:
            cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{need + 0.5:.3f}", "-i", p["clip"]]
        else:
            cmd += ["-ss", f"{p['from']:.3f}", "-t", f"{need + 0.5:.3f}", "-i", p["clip"]]
    if a.fit == "cover":
        fit = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    else:
        fit = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black"
    parts = []
    for i, p in enumerate(plan):
        parts.append(f"[{i}:v]fps={fps},{fit},setsar=1,format=yuv420p,trim=end_frame={p['frames']},"
                     f"setpts=PTS-STARTPTS[v{i}]")
    parts.append("".join(f"[v{i}]" for i in range(len(plan))) + f"concat=n={len(plan)}:v=1:a=0[cat]")
    last = "cat"
    flash = min(0.9, max(0.0, a.flash))            # never above 0.9: photosensitivity
    if drop is not None and flash > 0:
        d = round(drop * fps) / fps
        parts.append(f"color=white:s={W}x{H}:r={fps}:d={total / fps:.3f},format=rgba,"
                     f"colorchannelmixer=aa={flash},fade=t=out:st={d:.3f}:d=0.2:alpha=1[fl]")
        parts.append(f"[cat][fl]overlay=enable='between(t,{d:.3f},{d + 0.2:.3f})'[vout]")
        last = "vout"
    if not a.silent:
        cmd += ["-i", str(audio)]                  # inputs first, then the filter graph and maps
    cmd += ["-filter_complex", ";".join(parts), "-map", f"[{last}]"]
    if not a.silent:
        cmd += ["-map", f"{len(plan)}:a", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-frames:v", str(total), "-r", str(fps), "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-t", f"{total / fps:.3f}", str(a.out)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("ffmpeg failed:\n" + r.stderr[-2000:])
    a.out.with_suffix(".shots.json").write_text(json.dumps({"fps": fps, "shots": plan}, indent=1))
    print(f"written {a.out}  ({W}x{H}, {total / fps:.2f}s)")


if __name__ == "__main__":
    main()
