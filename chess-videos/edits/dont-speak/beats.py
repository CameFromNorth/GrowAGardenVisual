"""Measures the song: onsets (bass drum 35-130 Hz + snare 1.2-4.5 kHz) next to every beat of the film, level per second, where the singer begins and ends.  Run from chess-videos/.

The strokes are measured in band.flac, the song without the singer (separate.py): in the full mix the consonants of the singer look like snare strokes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

SR, HOP = 22050, 32


def onsets():
    """-> A, strength(t): second of the song where the array begins, onset strength sampled every HOP"""
    import librosa
    from scipy.signal import butter, sosfiltfilt
    A = P.SONG_IN - 1
    y, _ = librosa.load(str(P.BUILD / "band.flac"), sr=SR, offset=A, duration=P.DUR + 1.5)

    def env(a, b):
        x = sosfiltfilt(butter(3, [a, b], "band", fs=SR, output="sos"), y)
        e = np.sqrt(np.convolve(x ** 2, np.ones(220) / 220, "same")[::HOP])
        q = np.log10(e + 1e-4)
        d = np.maximum(np.r_[np.zeros(6), q[6:] - q[:-6]], 0) * e / e.mean()
        return d / d.std()
    onsets.drum = np.convolve(env(35, 130), np.hanning(17) / 8, "same")          # the bass drum alone: it tells beats from half beats
    onsets.cymbal = np.convolve(env(6000, 10500), np.hanning(17) / 8, "same")     # hi-hat and crash
    return A, np.convolve(env(35, 130) + env(1200, 4500), np.hanning(17) / 8, "same"), y


def nearest(A, o, t, w=.10):
    """time and strength of the strongest onset within w of song second t"""
    k, n = int((t - A) * SR / HOP), int(w * SR / HOP)
    q = o[max(0, k - n):k + n]
    return A + (max(0, k - n) + int(q.argmax())) * HOP / SR, float(q.max())


if __name__ == "__main__":
    A, o, y = onsets()
    for k in range(int(P.B1)):
        t = float(P.BEATS[k])
        q, s = nearest(A, o, t, .05)
        h, hs = nearest(A, o, t + P.T / 2, .05)
        print("%2d  %.3f  onset %+4.0f ms  strength %5.1f | half beat %5.1f" % (k, t, 1000 * (q - t), s, hs), "<- move" if k in P.LAND else "")
    import librosa
    y, _ = librosa.load(str(P.SONG), sr=SR)
    v, _ = librosa.load(str(P.BUILD / "voice.flac"), sr=SR)
    db = lambda z, t, d: round(float(20 * np.log10(np.sqrt((z[int(t * SR):int((t + d) * SR)] ** 2).mean()) + 1e-9)), 1)
    print("song, dB rms per second:", [db(y, P.SONG_IN + i, min(1, P.DUR - i)) for i in range(int(np.ceil(P.DUR)))])
    print("singer alone at the start:", {round(float(t), 2): round(db(v, t, .04)) for t in np.arange(P.SONG_IN, P.SONG_IN + .4, .04)})
    print("singer alone at the end:", {round(float(t), 2): round(db(v, t, .05)) for t in np.arange(205.8, 207.2, .05)})
