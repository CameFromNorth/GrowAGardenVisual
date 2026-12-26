"""The narrator in a cloned voice: Chatterbox (Resemble AI, MIT) from one reference recording, on the CPU, one sentence at a time, cached.

First take the room out of the recording: clean.py RAW.wav REF.wav.  What the engine makes goes through the same cleaner once more.

clone.py REF.wav            every sentence of story.py -> build/edits/fischer-story/voice_clone/ (skips what is done)
clone.py REF.wav --sample   only about 20 s of the cold open -> edits/private/fischer-story_voice_clone_sample.wav
clone.py REF.wav --first 12 only the first 12 sentences
clone.py REF.wav --again "One sentence."    another take of a sentence that voice.py check VOICE=clone hears wrongly
(--new: throw the cache away, after changing the reference)

Its own python, not .venv:  uv venv -p 3.11 build/clone-venv && uv pip install -p build/clone-venv/bin/python chatterbox-tts==0.1.7 "setuptools<81"
The cache has the same file names as the Kokoro cache: voice.CACHE = voice.BUILD / "voice_clone" puts it into the film.
The reference: one speaker, English, no music or echo; only its first 10 s shape the delivery, so the best part goes first."""
import argparse
import hashlib
import json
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
RAW, TAKES = CACHE / "engine", CACHE / "takes.json"
SAMPLE = V.ROOT / "edits/private/fischer-story_voice_clone_sample.wav"
STYLE = dict(exaggeration=.5, cfg_weight=.5)        # the defaults; a fast talker: cfg_weight .3


class Clone:
    """stands where voice.engine() stands: generate(text) in the reference voice"""
    def __init__(self, ref):
        self.ref, self.model = ref, None

    def generate(self, text, **_):                  # Kokoro's speaker number and speed mean nothing here
        import torch
        if self.model is None:                      # not before there is a sentence to make
            import librosa
            from chatterbox.tts import ChatterboxTTS
            x, sr = librosa.load(self.ref, sr=None)
            sf.write(str(CACHE / "ref.wav"), librosa.effects.trim(x, top_db=35)[0], sr)     # no silence inside the 10 s
            torch.set_num_threads(os.cpu_count())
            self.model = ChatterboxTTS.from_pretrained(device="cpu")
            self.model.prepare_conditionals(str(CACHE / "ref.wav"), exaggeration=STYLE["exaggeration"])
        torch.manual_seed(int(hashlib.sha1((text + "|again" * takes().get(text, 0)).encode()).hexdigest()[:8], 16))     # the same take every time
        x, sr = self.model.generate(text, **STYLE)[0].numpy().astype(np.float64), self.model.sr
        RAW.mkdir(parents=True, exist_ok=True)      # what the engine said, before the cleaner
        sf.write(str(RAW / (hashlib.sha1(text.encode()).hexdigest()[:16] + ".wav")), x.astype(np.float32), sr)
        return SimpleNamespace(samples=clean.clean(x, sr), sample_rate=sr)


def takes():
    return json.loads(TAKES.read_text()) if TAKES.exists() else {}


def use(ref, new=False):
    """from now on voice.say() speaks in the voice of ref, into CACHE"""
    mark, key = CACHE / "ref.sha1", hashlib.sha1(open(ref, "rb").read() + repr(STYLE).encode()).hexdigest()
    if new:
        shutil.rmtree(CACHE, ignore_errors=True)
    if mark.exists() and mark.read_text() != key:
        raise SystemExit(f"{CACHE} holds another reference or style: run again with --new")
    CACHE.mkdir(parents=True, exist_ok=True)
    mark.write_text(key)
    clone = Clone(ref)
    V.CACHE, V.engine = CACHE, lambda lex: clone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--new", action="store_true")
    ap.add_argument("--first", type=int)
    ap.add_argument("--again", action="append", default=[])
    a = ap.parse_args()
    use(a.ref, a.new)
    import story
    lines = list(dict.fromkeys(q for b in story.BEATS for q in b.sentences()))
    lines = lines[:a.first]
    for q in a.again:
        assert q in lines, q
        n = takes()
        n[q] = n.get(q, 0) + 1
        TAKES.write_text(json.dumps(n, indent=1))
        V.path(q).unlink(missing_ok=True)
        lines = a.again
    clips, total, t = [], 0.0, time.time()
    for i, q in enumerate(lines, 1):
        clips.append(V.say(q))
        total += len(clips[-1]) / V.SR
        print(f"{i}/{len(lines)}  {len(clips[-1]) / V.SR:.2f} s  {q}", flush=True)
        if a.sample and total >= 18:
            break
    print(f"{total:.0f} s of speech in {time.time() - t:.0f} s")
    if a.sample:
        x = V.polish(np.concatenate([np.concatenate([c, np.zeros(int(.42 * V.SR))]) for c in clips]))
        SAMPLE.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(SAMPLE), (x * .82 / np.abs(x).max()).astype(np.float32), V.SR, subtype="PCM_16")
        print(SAMPLE)


if __name__ == "__main__":
    main()
