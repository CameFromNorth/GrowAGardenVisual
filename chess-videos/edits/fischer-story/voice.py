"""The narrator: Kokoro v1.0 through sherpa-onnx, one sentence at a time, cached; and the Whisper round trip.

voice.py samples    three 15 s samples of the cold open -> edits/private/fischer-story_voice_<name>.wav
voice.py check      hears every sentence of story.py back and lists the ones that differ
voice.py check clone [12]   the same in the cloned voice (clone.py), for the first 12 sentences, and shows all it heard"""
import hashlib
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build/edits/fischer-story"
CACHE = BUILD / "voice"
MODEL = ROOT / "vendor/tts/kokoro-multi-lang-v1_0"
URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2"
SR = 48000
VOICES = dict(heart=(3, "us", .95), michael=(16, "us", .97), george=(26, "gb", 1.02))   # speaker number, lexicon, speed
VOICE = "michael"

# written for the ear: what is spoken instead of what the story says
EAR = {}


def use_clone():
    """from now on say() takes the sentences that clone.py has made in the owner's voice"""
    global CACHE, engine

    def engine(_):
        sys.exit("a sentence is missing in the cloned voice: run clone.py")
    CACHE = BUILD / "voice_clone"


def spoken(text):
    if text == "Four.":                                 # with a full stop it came out as "form"
        return "Four!"
    for a, b in EAR.items():
        text = re.sub(rf"\b{a}\b", b, text)
    return text


@lru_cache(2)
def engine(lex):
    import sherpa_onnx as s
    if not MODEL.exists():
        sys.exit(f"voice missing: curl -L {URL} | tar xj -C vendor/tts")
    d = str(MODEL) + "/"
    k = s.OfflineTtsKokoroModelConfig(model=d + "model.onnx", voices=d + "voices.bin", tokens=d + "tokens.txt", data_dir=d + "espeak-ng-data",
                                      lexicon=f"{d}lexicon-{lex}-en.txt,{d}lexicon-zh.txt", dict_dir=d + "dict")
    return s.OfflineTts(s.OfflineTtsConfig(model=s.OfflineTtsModelConfig(kokoro=k, num_threads=3), max_num_sentences=1))


def path(text, voice=VOICE, speed=1.0):
    return CACHE / (hashlib.sha1(f"{voice}|{VOICES[voice][2] * speed:.3f}|{spoken(text)}|3".encode()).hexdigest()[:16] + ".wav")


def say(text, voice=VOICE, speed=1.0):
    """one sentence as 48 kHz mono, without the silence at both ends"""
    sid, lex, sp = VOICES[voice]
    f = path(text, voice, speed)
    text = spoken(text)
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        a = engine(lex).generate(text, sid=sid, speed=sp * speed)
        x = np.asarray(a.samples, np.float64)
        w = int(.01 * a.sample_rate)
        r = np.sqrt((x[: len(x) // w * w].reshape(-1, w) ** 2).mean(1))
        on = np.nonzero(r > r.max() * .012)[0]
        x = x[max(0, on[0] * w - int(.03 * a.sample_rate)): (on[-1] + 1) * w + int(.06 * a.sample_rate)]
        n = int(.012 * a.sample_rate)
        x[:n] *= np.linspace(0, 1, n)
        x[-3 * n:] *= np.linspace(1, 0, 3 * n)
        x = signal.resample_poly(x, SR, a.sample_rate)
        sf.write(str(f), x.astype(np.float32), SR, subtype="FLOAT")
    return sf.read(str(f))[0]


def polish(x):
    """rumble out, a little chest and presence, even level: a close microphone"""
    x = signal.sosfilt(signal.butter(2, 70, "hp", fs=SR, output="sos"), x)
    low = signal.sosfilt(signal.butter(1, [110, 260], "bp", fs=SR, output="sos"), x)
    pres = signal.sosfilt(signal.butter(1, [2600, 5200], "bp", fs=SR, output="sos"), x)
    x = x + .18 * low + .16 * pres
    env = np.sqrt(signal.sosfiltfilt(signal.butter(1, 9, "lp", fs=SR, output="sos"), x ** 2).clip(1e-10))
    loud = np.percentile(env[env > env.max() * .05], 60)
    g = np.where(env > loud * .7, (env / (loud * .7)) ** -.42, 1.0)                 # about 1.7 : 1 above the middle of the voice
    x = x * signal.sosfiltfilt(signal.butter(1, 14, "lp", fs=SR, output="sos"), g)
    return x


# ---- the round trip ------------------------------------------------------------------------------------------------------------------
NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}


def norm(s):
    s = s.lower().replace("-", " ").replace("ç", "c").replace("defence", "defense").replace("½", " and a half")
    w, out = re.sub(r"[^a-z0-9 ]+", "", s.replace("'", "")).split(), []
    for q in w:
        if q in NUM:
            q = NUM[q]
            if out and out[-1] in {str(v) for v in TENS.values()} and int(q) < 10:
                out[-1] = str(int(out[-1]) + int(q))
                continue
        elif q in TENS:
            q = str(TENS[q])
        out.append(q)
    return "".join(out)


@lru_cache(1)
def ear():
    import sherpa_onnx
    d = ROOT / "vendor/asr/sherpa-onnx-whisper-small"
    return sherpa_onnx.OfflineRecognizer.from_whisper(encoder=str(d / "small-encoder.int8.onnx"), decoder=str(d / "small-decoder.int8.onnx"), tokens=str(d / "small-tokens.txt"),
                                                      language="en", task="transcribe", num_threads=3)


def hear(x):
    y = signal.resample_poly(np.concatenate([np.zeros(SR // 2), x, np.zeros(SR)]), 1, 3).astype(np.float32)
    s = ear().create_stream()
    s.accept_waveform(16000, y)
    ear().decode_stream(s)
    return s.result.text.strip()


def check(first=None, tell=False):
    sys.path.insert(0, str(ROOT))
    from engine.asr import edit_distance
    import story
    bad = 0
    lines = list(dict.fromkeys(q for b in story.BEATS for q in b.sentences()))[:first]
    for q in lines:
        h = hear(say(q))
        a, b = norm(q), norm(h)
        sim = 1 - edit_distance(a, b) / max(1, len(a))
        if sim < .97 or tell:
            bad += sim < .85
            print(f"{'<<' if sim < .85 else '  '} {sim:.2f}  {q}\n         heard: {h}", flush=True)
    print(f"{len(lines)} sentences, {bad} under 0.85")


def samples():
    t = ["Iceland, nineteen seventy-two.", "One American came to play chess against a whole country.", "In the very first game, he took a pawn that nobody takes.",
         "The door closed behind his bishop, and it never got out.", "So how did one man beat a whole country, at its own game?"]
    for v in VOICES:
        x = np.concatenate([np.concatenate([say(q, v), np.zeros(int(.42 * SR))]) for q in t])
        x = polish(x)
        x *= .82 / np.abs(x).max()
        sf.write(str(ROOT / f"edits/private/fischer-story_voice_{v}.wav"), x.astype(np.float32), SR, subtype="PCM_16")
        print(v, round(len(x) / SR, 1), "s; heard:", hear(x))


if __name__ == "__main__":
    if sys.argv[1:3] == ["check", "clone"]:
        use_clone()
        check(int(sys.argv[3]) if sys.argv[3:] else None, True)
    else:
        {"samples": samples, "check": check}[sys.argv[1]]()
