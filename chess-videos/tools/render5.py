#!/usr/bin/env python3
"""Render a Stil 5 script (see STYLE5.md).

  tools/render5.py scripts5/<id>.json --frames 0,3.2,8.4      stills -> build/style5/frames
  tools/render5.py scripts5/<id>.json --draft                 540x960 preview with song -> out5/private/<id>_draft.mp4
  tools/render5.py scripts5/<id>.json                         out5/private/<id>.mp4, out5/<id>_silent.mp4, out5/<id>_sfx.mp4
  tools/render5.py scripts5/<id>.json --remux-audio           only the sound again (same picture)
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from engine5 import audio5, duel, validate5  # noqa: E402

_F = None


def _init(sc, W, H, hq):
    global _F
    import cv2
    cv2.setNumThreads(1)
    _F = duel.Frames(sc, W, H, hq=hq)


def _one(i):
    return _F.frame(i).tobytes()


def _still(i):
    p = ROOT / "build" / "style5" / "frames" / f"{_F.tl.script4['id']}_{i / 30:06.2f}.png"
    Image.fromarray(_F.frame(i)).save(p)
    return str(p)


def mux(v, wav, out, gain=0.0):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "256k"] + (["-af", f"volume={gain}dB"] if gain else []) +
                   ["-movflags", "+faststart", str(out)], check=True)
    wav.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--frames")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--remux-audio", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    sc = json.loads(Path(a.script).read_text())
    sid = sc["id"]
    validate5.check(sc)
    W, H = (540, 960) if a.draft else (1080, 1920)
    if a.frames:
        (ROOT / "build" / "style5" / "frames").mkdir(parents=True, exist_ok=True)
        fr = [int(round(float(x) * 30)) for x in a.frames.split(",")]
        with mp.Pool(min(a.workers, len(fr)), _init, (sc, W, H, not a.draft)) as pool:
            print("\n".join(pool.map(_still, fr, chunksize=1)))
        return
    pub, prv = ROOT / "out5", ROOT / "out5" / "private"
    sfxn = "_draft" if a.draft else ""
    silent = (prv if a.draft else pub) / f"{sid}{sfxn}_silent.mp4"
    tl = duel.compile5(sc)
    n = int(round(tl.duration * 30))
    if not a.remux_audio:
        tmp = silent.with_suffix(".partial.mp4")
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30",
                              "-i", "-", "-c:v", "libx264", "-preset", "veryfast" if a.draft else "slow", "-crf",
                              "24" if a.draft else "19", "-pix_fmt", "yuv420p", "-profile:v", "high", "-tune", "film",
                              "-movflags", "+faststart", "-an", str(tmp)], stdin=subprocess.PIPE)
        t0 = time.time()
        with mp.Pool(a.workers, _init, (sc, W, H, not a.draft)) as pool:
            for i, buf in enumerate(pool.imap(_one, range(n), chunksize=2)):
                p.stdin.write(buf)
                if i % 90 == 0:
                    print(f"  frame {i}/{n} {time.time() - t0:.0f}s", flush=True)
        p.stdin.close()
        if p.wait():
            raise SystemExit("ffmpeg failed")
        tmp.replace(silent)
    wav = prv / f"{sid}{sfxn}.wav"
    print("  song:", audio5.build_song(tl, wav, ROOT / sc["song"]["file"], sc["song"]["gain_db"]))
    mux(silent, wav, prv / f"{sid}{sfxn}.mp4")
    if not a.draft:
        from engine2 import audio as A
        wav = pub / f"{sid}_sfx.wav"
        print("  sfx:", A.build(tl, wav, mode="sfx"))
        mux(silent, wav, pub / f"{sid}_sfx.mp4", -0.8)
    print("done")


if __name__ == "__main__":
    main()
