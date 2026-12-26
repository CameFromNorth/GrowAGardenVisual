"""The narrator in a cloned voice: Chatterbox (Resemble AI, MIT) from one reference recording, on the CPU, one sentence at a time, cached.

First take the room out of the recording: clean.py RAW.wav REF.wav.  What the engine makes goes through the same cleaner once more.

clone.py REF.wav                 two takes of every sentence of story.py -> build/edits/fischer-story/voice_clone/take0, take1 (skips what is done)
clone.py REF.wav --first 12      only the first 12 sentences;   --takes 3   three of each
clone.py REF.wav --more list.txt two more takes (or --takes N) of the sentences in the list, one a line (pick.py writes it)
(--new: throw everything away, after changing the reference or STYLE)
Then pick.py chooses the take that goes into the film.

Its own python, not .venv:  uv venv -p 3.11 build/clone-venv && uv pip install -p build/clone-venv/bin/python chatterbox-tts==0.1.7 "setuptools<81"
The cache has the same file names as the Kokoro cache: voice.CACHE = voice.BUILD / "voice_clone" puts it into the film.
The reference: one speaker, English, no music or echo; only its first 10 s shape the delivery, so the best part goes first."""
import argparse
import hashlib
import os
import shutil
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf

import clean
import voice as V

os.environ.setdefault("HF_HOME", str(V.ROOT / "vendor/clone/hf"))
os.environ.setdefault("TQDM_DISABLE", "1")
CACHE = V.BUILD / "voice_clone"
STYLE = dict(exaggeration=.8, cfg_weight=.35)       # livelier than the engine's .5 / .5: measured, pitch moves about a tenth more and lies two semitones higher

# alone, the engine makes noises out of one or two words: these are spoken in company and cut out at the pauses
TOGETHER = {}
for _q in ("One. Two. Three. Four. Five.", "Ten years. Twenty.", "Eleven games. Eleven wins.", "It worked. He won.", "The moves were still young. He won again.", "The hall began to clap. He won."):
    _p = [w + "." for w in _q.rstrip(".").split(". ")]
    for _i, _w in enumerate(_p):
        if _w in ("One.", "Two.", "Three.", "Four.", "Five.", "Twenty.", "Eleven wins.", "It worked.", "He won again.", "The hall began to clap."):
            TOGETHER[_w] = (_q, _i, len(_p))

# written for the ear of this engine, where every plain take was heard wrongly; tried in turn
RESPELL = {
    "One man came to play chess against a whole country.": ["One man came to play chess against uh whole country.", "One man came to play chess, against a, whole country.", "One man came to play chess against ah whole country."],
    "Then he told a magazine what he believed.": ["Then he told uh magazine what he believed.", "Then, he told ah magazine what he believed.", "Then he told a, magazine, what he believed."],
    "The hall began to clap.": ["The hahl began to clap.", "The holl began to clap.", "The hall, began to clap.", "The hoall began to clap."],
}


def pieces(x, sr, n):
    """a recording of n short sentences, cut in the middle of its n - 1 longest pauses"""
    w = sr // 100
    e = np.sqrt((x[:len(x) // w * w].reshape(-1, w) ** 2).mean(1))
    e = np.convolve(e, np.ones(3) / 3, "same")
    low, runs, s = e < np.percentile(e, 90) * .06, [], None
    for i, z in enumerate([*low, False]):
        if z and s is None:
            s = i
        if not z and s is not None:
            if s > 0 and i < len(low):
                runs.append((i - s, (i + s) // 2))
            s = None
    cut = [0, *sorted(c * w for _, c in sorted(runs)[-(n - 1):]), len(x)]
    return [x[a:b] for a, b in zip(cut, cut[1:])] + [x[:0]] * (n + 1 - len(cut))


class Clone:
    """stands where voice.engine() stands: generate(text) in the reference voice"""
    def __init__(self, ref):
        self.ref, self.model, self.take, self.threads, self.last = ref, None, 0, os.cpu_count(), {}

    def generate(self, text, **_):                  # Kokoro's speaker number and speed mean nothing here
        import torch
        if self.model is None:                      # not before there is a sentence to make
            import librosa
            from chatterbox.tts import ChatterboxTTS
            x, sr = librosa.load(self.ref, sr=None)
            tmp = CACHE / f"ref{os.getpid()}.wav"
            sf.write(str(tmp), librosa.effects.trim(x, top_db=35)[0], sr)      # no silence at the start of the 10 s
            torch.set_num_threads(self.threads)
            self.model = ChatterboxTTS.from_pretrained(device="cpu")
            self.model.prepare_conditionals(str(tmp), exaggeration=STYLE["exaggeration"])
            tmp.unlink()
        text = text.replace("Four!", "Four.")
        if text in TOGETHER:
            q, i, n = TOGETHER[text]
            if (q, self.take) not in self.last:
                self.last[q, self.take] = pieces(self.generate(q).samples, self.model.sr, n)
            x = self.last[q, self.take][i]
            return SimpleNamespace(samples=x if len(x) > 2400 else np.random.default_rng(1).normal(0, .001, 9600), sample_rate=self.model.sr)
        said = RESPELL[text][self.take % len(RESPELL[text])] if text in RESPELL and self.take > 4 else text
        torch.manual_seed(int(hashlib.sha1((text + "|again" * self.take).encode()).hexdigest()[:8], 16))     # the same take every time
        x, sr = self.model.generate(said, **STYLE)[0].numpy().astype(np.float64), self.model.sr
        return SimpleNamespace(samples=clean.clean(x, sr), sample_rate=sr)


def use(ref, new=False):
    """from now on voice.say() speaks in the voice of ref"""
    mark, key = CACHE / "ref.sha1", hashlib.sha1(open(ref, "rb").read() + repr(STYLE).encode()).hexdigest()
    if new:
        shutil.rmtree(CACHE, ignore_errors=True)
    if mark.exists() and mark.read_text() != key:
        raise SystemExit(f"{CACHE} holds another reference or style: run again with --new")
    CACHE.mkdir(parents=True, exist_ok=True)
    mark.write_text(key)
    clone = Clone(ref)
    V.engine = lambda lex: clone
    return clone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--new", action="store_true")
    ap.add_argument("--first", type=int)
    ap.add_argument("--takes", type=int, default=2)
    ap.add_argument("--more")
    ap.add_argument("--share", default="1/1", help="1/2 and 2/2: two processes at once, 5 GB each")
    a = ap.parse_args()
    clone = use(a.ref, a.new)
    import story
    lines = list(dict.fromkeys(q for b in story.BEATS for q in b.sentences()))[:a.first]
    if a.more:
        want = [q for q in open(a.more, encoding="utf-8").read().splitlines() if q]
        assert set(want) <= set(lines), set(want) - set(lines)
        jobs = []
        for q in want:
            k = 0
            while (CACHE / f"take{k}" / V.path(q).name).exists():
                k += 1
            jobs += [(k + n, q) for n in range(a.takes)]
    else:
        jobs = [(k, q) for k in range(a.takes) for q in lines]
    me, of = map(int, a.share.split("/"))
    jobs, clone.threads = jobs[me - 1::of], max(1, os.cpu_count() // of)
    total, t = 0.0, time.time()
    for i, (k, q) in enumerate(jobs, 1):
        clone.take, V.CACHE = k, CACHE / f"take{k}"
        n = len(V.say(q)) / V.SR
        total += n
        print(f"{i}/{len(jobs)}  take {k}  {n:.2f} s  {q}", flush=True)
    print(f"{total:.0f} s of speech in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
