"""render.py [--draft] [--workers N] [--audio] [--from b] [--to b]
Full run: edits/out/two-guns_silent.mp4, _sfx.mp4 (public) and edits/private/two-guns.mp4 (with the song)."""
import argparse
import multiprocessing as mp
import subprocess
import time

import plan as P

E = P.ROOT / "edits"
BUILD = P.ROOT / "build/edits/two-guns"
ST = None


def init(R, goal):
    global ST
    import cv2
    import scene
    cv2.setNumThreads(1)
    ST = scene.Stage(R, goal)


def one(i):
    return ST.frame(i, ST.R).tobytes()


def mux(v, wav, out, ss=0.0):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-ss", str(ss), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                    "-shortest", "-movflags", "+faststart", str(out)], check=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--draft", action="store_true")
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--audio", action="store_true")
    a.add_argument("--from", dest="b0", type=float)
    a.add_argument("--goal", default="squad", help="squad or stand-ins")
    a.add_argument("--to", dest="b1", type=float)
    a = a.parse_args()
    R = .5 if a.draft else 1.0
    w, h = int(1080 * R), int(1920 * R)
    f0 = int(P.T(a.b0) * 30) if a.b0 is not None else 0
    f1 = min(P.NF, int(P.T(a.b1) * 30)) if a.b1 is not None else P.NF
    part = f0 > 0 or f1 < P.NF
    silent = BUILD / ("part_silent.mp4" if part else "draft_silent.mp4") if a.draft or part else E / "out/two-guns_silent.mp4"
    if not a.audio:
        tmp = BUILD / ("tmp_draft.mp4" if a.draft else "tmp.mp4")
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                              "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                              "-c:v", "libx264", "-preset", "veryfast" if a.draft else "slow", "-crf", "25" if a.draft else "21", "-pix_fmt", "yuv420p", "-profile:v", "high",
                              "-maxrate", "13M", "-bufsize", "26M", "-movflags", "+faststart", "-an", str(tmp)], stdin=subprocess.PIPE)
        t0 = time.time()
        with mp.get_context("spawn").Pool(a.workers, init, (R, a.goal)) as pool:
            for k, b in enumerate(pool.imap(one, range(f0, f1), chunksize=4)):
                p.stdin.write(b)
                if k % 150 == 0:
                    print(k, f1 - f0, f"{time.time() - t0:.0f}s", flush=True)
        p.stdin.close()
        assert p.wait() == 0
        tmp.replace(silent)
        print("picture", f"{time.time() - t0:.0f}s", flush=True)
    import sound
    ws, wf = BUILD / "song.wav", BUILD / "sfx.wav"
    print(sound.build(ws, wf), flush=True)
    if a.draft or part:
        mux(silent, ws, BUILD / ("part.mp4" if part else "draft.mp4"), f0 / 30)
    else:
        mux(silent, ws, E / "private/two-guns.mp4")
        mux(silent, wf, E / "out/two-guns_sfx.mp4")
    print("done", (f1 - f0) / 30)


if __name__ == "__main__":
    main()
