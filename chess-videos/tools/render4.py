#!/usr/bin/env python3
"""Render a Stil 4 script (1080x1920 only).

  .venv/bin/python tools/render4.py scripts4/reti-tartakower.json                # -> out4/<id>.mp4, _sfx, _silent
  .venv/bin/python tools/render4.py scripts4/reti-tartakower.json --draft        # 540x960, no motion blur
  .venv/bin/python tools/render4.py scripts4/reti-tartakower.json --frames 2,17.2   # stills -> build/style4/frames
  .venv/bin/python tools/render4.py scripts4/reti-tartakower-template.json \\
        --music music_in/gotham-my-ordinary-life-template.mp3                  # -> out4/private/<id>.mp4
  .venv/bin/python tools/render4.py scripts4/x.json --remux-audio                # rebuild only the sound tracks
  .venv/bin/python tools/render4.py scripts4/x.json --no-sfx --workers 4         # <id>.mp4 + <id>_silent.mp4 only
  .venv/bin/python tools/render4.py scripts4/<game>-<song>.json --music music_in/song.mp3 --public-extras
        # -> out4/private/<id>.mp4 (with the song) + out4/<id>_silent.mp4 + out4/<id>_sfx.mp4 (same cut, no song)

The script's own track ("music": path) drives the beat grid; --music overrides it (third-party songs always go
to the git-ignored out4/private/). Sync cues ("sync": beat/downbeat/drop) must land within 1 frame or the render
stops; the chess-truth + classification check (tools/validate4.py) runs first.
"""
from __future__ import annotations

import argparse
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

from engine2 import timeline as T2  # noqa: E402
from engine4 import timeline4 as T4  # noqa: E402

W0, H0 = 1080, 1920
_R = None
_U = None


def _init(script, W, H, fps, grain, mblur, bm=None, t_end=None):
    global _R, _U
    import cv2
    cv2.setNumThreads(1)
    from engine4.render import Renderer
    from engine4.ui import UI
    tl = T4.compile4(script, fps, beat_time=bm, t_end=t_end)
    _R = Renderer(tl, W, H, grain=grain, mblur=mblur)
    _U = UI(tl, W, H, _R)


def _frame(i):
    t = i / _R.tl.fps
    return i, _U.apply(_R.frame(i), t).tobytes()


def build_audio(tl, wav: Path, mode, music=None, bm=None):
    from engine2 import audio as A
    if mode == "music" and music.get("constant_gain"):       # song cuts: the song is never ducked (engine4/audio4.py)
        from engine4 import audio4
        return audio4.build_song(tl, wav, music["path"], bm.song_offset, lift_db=music.get("build_lift_db", 0.0),
                                 t_drop=music.get("drop"))
    if mode == "music":
        return A.build_music(tl, wav, music["path"], bm.song_offset, music.get("gain", 0.0),
                             sparse=music.get("sparse", False), normalize=music.get("normalize", True))
    return A.build(tl, wav, mode="sfx")


def mux(video: Path, wav: Path | None, out: Path, gain_db: float = 0.0):
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(video)]
    if wav:
        cmd += ["-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k"]
        if gain_db:
            cmd += ["-af", f"volume={gain_db}dB"]       # headroom for AAC inter-sample overshoot
    else:
        cmd += ["-an"]
    cmd += ["-c:v", "copy", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)


def render_video(script, out: Path, W, H, fps, draft, workers, bm=None, t_end=None):
    tl = T4.compile4(script, fps, beat_time=bm, t_end=t_end)
    n = int(round(tl.duration * fps))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", "slow" if not draft else "veryfast", "-crf", "20" if not draft else "24",
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-tune", "film", "-movflags", "+faststart", "-an", str(tmp)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    with mp.Pool(workers, initializer=_init, initargs=(script, W, H, fps, not draft, not draft, bm, t_end)) as pool:
        for k, (i, buf) in enumerate(pool.imap(_frame, range(n), chunksize=2)):
            p.stdin.write(buf)
            if k % 90 == 0:
                el = time.time() - t0
                print(f"  frame {k}/{n}  {el:.0f}s  ({(k + 1) / max(el, 1e-3):.1f} fps)", flush=True)
    p.stdin.close()
    if p.wait() != 0:
        raise SystemExit("ffmpeg failed")
    tmp.replace(out)
    el = time.time() - t0
    print(f"  -> {out}  {n} frames in {el:.0f}s ({n / el:.2f} fps)")
    return tl


def music_setup(script, music_path, fps, sid, skip_check=False, music_start="auto", music_drop=None):
    from engine2 import musicsync as MS
    mf = script.get("music_fit", {})
    an = MS.analyse(music_path)
    m_start = float(music_start) if music_start != "auto" else mf.get("start")
    m_drop = music_drop if music_drop is not None else mf.get("drop")
    bm, info = MS.beat_map(an, T4.expand(script)[0], m_start, fps, m_drop)   # ply cues -> moves (landing = sync)
    t_end = an["duration"] - bm.song_offset if mf.get("to_end") else None
    if mf.get("end") is not None:                     # hard stop inside the song (e.g. a template's last frame)
        t_end = float(mf["end"]) - bm.song_offset
    tl = T4.compile4(script, fps, beat_time=bm, t_end=t_end)
    rows, fails = MS.sync_report(tl, bm, fps, an)
    lines = [f"{sid} with {Path(music_path).name}: tempo {an['tempo']:.3f} bpm, drop @ {an['drop_time']:.3f}s,"
             f" song start {bm.song_offset:.3f}s ({info['mode']}), video {tl.duration:.3f}s, fps {fps}"]
    for (t, kind, desc, off, k, ok) in rows:
        lines.append(f"  {t:7.3f}s  {kind:9s} {desc:24s} beat {k:4d}  offset {off:+6.1f} ms  {'ok' if ok else 'FAIL'}")
    offs = MS.all_event_offsets(tl, bm, fps)
    ao = np.abs([o for _, _, o in offs])
    lines.append(f"  all {len(offs)} cuts/flashes/landings vs nearest beat or half-beat: median {np.median(ao):.1f} ms,"
                 f" max {ao.max():.1f} ms, within 1 frame: {np.mean(ao <= 1000 / fps + 0.5) * 100:.0f}%")
    rep = "\n".join(lines)
    print(rep)
    d = ROOT / "build" / "style4"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"sync_{sid}_{Path(music_path).stem}.txt").write_text(rep + "\n")
    if fails and not skip_check:
        raise SystemExit(f"{len(fails)} sync cue(s) more than 1 frame off a beat")
    music = {"path": str(music_path), "gain": 0.0, "sparse": bool(mf.get("sparse_sfx")),
             "normalize": not mf.get("as_mastered", False), "constant_gain": bool(mf.get("constant_gain")),
             "build_lift_db": mf.get("build_lift_db") or 0.0, "drop": m_drop}
    return bm, t_end, music


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--frames", help="comma separated seconds -> PNG stills")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--music", help="override the script's track (third-party songs -> out4/private)")
    ap.add_argument("--music-start", default="auto")
    ap.add_argument("--music-drop", type=float)
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--remux-audio", action="store_true")
    ap.add_argument("--only", choices=["all", "main"], default="all", help="main = only the version with music")
    ap.add_argument("--no-sfx", action="store_true", help="skip the SFX-only version (keep <id>.mp4 + <id>_silent.mp4)")
    ap.add_argument("--public-extras", action="store_true",
                    help="with a third-party --music: also write out4/<id>_silent.mp4 and out4/<id>_sfx.mp4 of the same "
                         "cut (no song in them; the song version stays in out4/private)")
    a = ap.parse_args()

    sp = Path(a.script)
    script = T2.load(sp)
    sid = script["id"]
    music_path = a.music or (str(ROOT / script["music"]) if script.get("music") else None)
    private = bool(a.music) and (ROOT / "assets4" / "music") not in Path(a.music).resolve().parents
    outdir = ROOT / "out4" / ("private" if private else "")
    bm = t_end = music = None
    if music_path:
        bm, t_end, music = music_setup(script, music_path, a.fps, sid, a.skip_check, a.music_start, a.music_drop)
    if not a.skip_check and not a.frames:
        from engine4 import validate4
        errs, notes = validate4.check(script, T4.compile4(script, a.fps, beat_time=bm, t_end=t_end))
        for nline in notes:
            print("  ok ", nline)
        if errs:
            for e in errs:
                print("ERR", e)
            raise SystemExit("Stil 4 truth/classification check failed")
    W, H = (W0 // 2, H0 // 2) if a.draft else (W0, H0)

    if a.frames:
        from engine4.render import Renderer
        from engine4.ui import UI
        tl = T4.compile4(script, a.fps, beat_time=bm, t_end=t_end)
        R = Renderer(tl, W, H, grain=not a.draft, mblur=not a.draft)
        U = UI(tl, W, H, R)
        fd = ROOT / "build" / "style4" / "frames"
        fd.mkdir(parents=True, exist_ok=True)
        for s in a.frames.split(","):
            fi = int(round(float(s) * a.fps))
            img = U.apply(R.frame(fi), fi / a.fps)
            pth = fd / f"{sid}_{float(s):06.2f}.png"
            Image.fromarray(img).save(pth)
            print(pth)
        return

    suffix = "_draft" if a.draft else ""
    silent = outdir / f"{sid}{suffix}_silent.mp4"
    if not a.remux_audio:
        print(f"render {sid} {W}x{H}@{a.fps}")
        render_video(script, silent, W, H, a.fps, a.draft, a.workers, bm=bm, t_end=t_end)
    tl = T4.compile4(script, a.fps, beat_time=bm, t_end=t_end)
    if music:
        wav = outdir / f"{sid}{suffix}.wav"
        print("  audio (music):", build_audio(tl, wav, "music", music, bm))
        mux(silent, wav, outdir / f"{sid}{suffix}.mp4")
        wav.unlink()
        print("  ->", outdir / f"{sid}{suffix}.mp4")
    pubdir = ROOT / "out4"
    if (not private and a.only == "all" and not a.no_sfx) or (private and a.public_extras):
        wav = pubdir / f"{sid}{suffix}_sfx.wav"
        print("  audio (sfx only):", build_audio(tl, wav, "sfx"))
        mux(silent, wav, pubdir / f"{sid}{suffix}_sfx.mp4", gain_db=-0.8)
        wav.unlink()
        print("  ->", pubdir / f"{sid}{suffix}_sfx.mp4")
    if private and a.public_extras:
        silent.replace(pubdir / f"{sid}{suffix}_silent.mp4")
        print("  ->", pubdir / f"{sid}{suffix}_silent.mp4")
    elif private or a.only == "main":
        silent.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
