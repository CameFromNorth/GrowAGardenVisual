"""render.py [--draft] [--workers N]  -> silent, sfx (public) and song version (private)"""
import argparse
import multiprocessing as mp
import subprocess
import time

import game as G

O = G.ROOT / "edits"
BUILD = G.ROOT / "build/edits/pawn-race"
SC = None


def init(R):
    global SC
    import cv2
    import scene
    cv2.setNumThreads(1)
    SC = scene.Scene(R)


def one(i):
    return SC.frame(i).tobytes()


def mux(v, wav, out):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                    "-movflags", "+faststart", str(out)], check=True)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--draft", action="store_true"); a.add_argument("--workers", type=int, default=1); a.add_argument("--audio", action="store_true")
    a = a.parse_args()
    R = .5 if a.draft else 1.0
    w, h = int(1080 * R), int(1920 * R)
    silent = BUILD / "draft_silent.mp4" if a.draft else O / "out/pawn-race_silent.mp4"
    if not a.audio:
        tmp = BUILD / ("tmp_draft.mp4" if a.draft else "tmp.mp4")
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                              "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                              "-c:v", "libx264", "-preset", "veryfast" if a.draft else "slow", "-crf", "24" if a.draft else "18", "-pix_fmt", "yuv420p", "-profile:v", "high",
                              "-maxrate", "24M", "-bufsize", "36M", "-movflags", "+faststart", "-an", str(tmp)], stdin=subprocess.PIPE)
        t0 = time.time()
        with mp.get_context("spawn").Pool(a.workers, init, (R,)) as pool:
            for i, b in enumerate(pool.imap(one, range(G.NF), chunksize=4)):
                p.stdin.write(b)
                if i % 150 == 0:
                    print(i, G.NF, f"{time.time() - t0:.0f}s", flush=True)
        p.stdin.close(); assert p.wait() == 0
        tmp.replace(silent)
    import sound
    ws, wf = BUILD / "song.wav", BUILD / "sfx.wav"
    print(sound.build(ws, wf))
    mux(silent, ws, BUILD / "draft.mp4" if a.draft else O / "private/pawn-race.mp4")
    if not a.draft:
        mux(silent, wf, O / "out/pawn-race_sfx.mp4")
    print("done", G.NF / 30)


if __name__ == "__main__":
    main()
