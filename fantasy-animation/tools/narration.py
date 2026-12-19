#!/usr/bin/env python3
"""Narration TTS + timeline builder.

Reads story/script.json, synthesizes each shot's line with Kokoro (af_heart),
trims silence, lays the lines out on a timeline that totals ~99 s, estimates
per-word timings, and writes:
  build/timeline.json
  build/narration.wav (48 kHz mono, 16-bit)
  build/lines/sNN.wav (trimmed per-line clips, 48 kHz) - handy for debugging

Deterministic: per-line audio is cached by (text, voice, speed) hash in the
scratchpad cache dir, and the layout is a pure function of the clip lengths.

Usage: python3 tools/narration.py [--voice af_heart] [--force]
"""
import argparse, hashlib, json, math, os, re, sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH = os.environ.get("FA_SCRATCH", "/tmp/claude-0/s/851137849843/scratchpad/fa")
MODEL_DIR = os.path.join(SCRATCH, "tts")
CACHE_DIR = os.path.join(SCRATCH, "tts_cache")
MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"

SR_OUT = 48000
TARGET = 99.0
CARD_DUR = 2.8            # s25 end card
LEAD = 0.22               # silence at the start of a shot before its line
FIRST_LEAD = 0.30         # s01: let the hook headline land first
# extra silent "breathing" beats, seconds (scaled together if needed)
BEATS_TAIL = {"s01": 0.35, "s08": 0.30, "s11": 1.20, "s13": 0.40, "s14": 0.40,
              "s16": 0.40, "s17": 0.90, "s21": 0.40, "s22": 0.50, "s24": 0.60}
BEATS_HEAD = {"s02": 0.40, "s09": 0.40, "s15": 0.50, "s18": 0.50, "s20": 1.00, "s23": 0.40}
# pauses inserted between sentences of one line (lines are synthesized per sentence)
SENT_PAUSE = {"...": 0.55, ".": 0.38, "?": 0.38, "!": 0.38}
MIN_SHOT = 2.2
GAP_MIN, GAP_MAX = 0.25, 0.60


def ensure_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for fn in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        p = os.path.join(MODEL_DIR, fn)
        if not os.path.exists(p) or os.path.getsize(p) < 1_000_000:
            import urllib.request
            print("downloading", fn, file=sys.stderr)
            urllib.request.urlretrieve(MODEL_URL + fn, p)


_kokoro = None
def kokoro():
    global _kokoro
    if _kokoro is None:
        ensure_models()
        from kokoro_onnx import Kokoro
        _kokoro = Kokoro(os.path.join(MODEL_DIR, "kokoro-v1.0.onnx"), os.path.join(MODEL_DIR, "voices-v1.0.bin"))
    return _kokoro


def synth(text, voice, speed, force=False):
    """Returns float32 mono at 24 kHz (cached)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = hashlib.sha1(f"{voice}|{speed:.3f}|{text}".encode()).hexdigest()[:16]
    p = os.path.join(CACHE_DIR, key + ".wav")
    if os.path.exists(p) and not force:
        a, sr = sf.read(p, dtype="float32")
        return a, sr
    lang = "en-gb" if voice.startswith("b") else "en-us"
    a, sr = kokoro().create(text, voice=voice, speed=speed, lang=lang)
    a = np.asarray(a, dtype=np.float32)
    sf.write(p, a, sr, subtype="FLOAT")
    return a, sr


def split_sentences(line):
    """['It flickered once...', 'and went dark.'] with the pause after each."""
    parts = re.findall(r".+?(?:\.\.\.|[.?!]|$)(?:\s+|$)", line.strip())
    parts = [p.strip() for p in parts if p.strip()]
    out = []
    for p in parts:
        end = "..." if p.endswith("...") else (p[-1] if p[-1] in ".?!" else "")
        out.append((p, SENT_PAUSE.get(end, 0.0)))
    return out


def synth_line(line, voice, speed, force=False):
    """Synthesize a line sentence by sentence; returns (audio, sr, chunks)
    where chunks = [(text, t_start, t_end)] within the joined clip."""
    pieces, chunks, t = [], [], 0.0
    sents = split_sentences(line)
    sr = 24000
    for i, (txt, pause) in enumerate(sents):
        a, sr = synth(txt, voice, speed, force)
        a = trim(a, sr)
        chunks.append((txt, t, t + len(a) / sr))
        pieces.append(a)
        t += len(a) / sr
        if i < len(sents) - 1:
            pieces.append(np.zeros(int(pause * sr), np.float32))
            t += int(pause * sr) / sr
    return np.concatenate(pieces), sr, chunks


def envelope_db(a, sr, win=0.01):
    n = max(1, int(sr * win))
    pad = (-len(a)) % n
    x = np.concatenate([a, np.zeros(pad, np.float32)]).reshape(-1, n)
    rms = np.sqrt((x ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms / (rms.max() + 1e-12)), n


def trim(a, sr, thresh_db=-42.0, pad=0.025):
    db, n = envelope_db(a, sr)
    idx = np.where(db > thresh_db)[0]
    if len(idx) == 0:
        return a
    s = max(0, idx[0] * n - int(pad * sr))
    e = min(len(a), (idx[-1] + 1) * n + int(pad * sr))
    out = a[s:e].copy()
    # tiny fades to avoid clicks
    f = int(0.006 * sr)
    out[:f] *= np.linspace(0, 1, f)
    out[-f:] *= np.linspace(1, 0, f)
    return out


def internal_pauses(a, sr, thresh_db=-38.0, min_len=0.09):
    """Centres (seconds) and lengths of silent stretches inside the clip."""
    db, n = envelope_db(a, sr)
    quiet = db < thresh_db
    res = []
    i = 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            st, en = i * n / sr, j * n / sr
            if en - st >= min_len and i > 0 and j < len(quiet):
                res.append((st, en))
            i = j
        else:
            i += 1
    return res


VOWELS = "aeiouy"
def syllables(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    groups = re.findall(r"[aeiouy]+", w)
    c = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and c > 1:
        c -= 1
    return max(1, c)


def clean_word(tok):
    # strip punctuation except apostrophes inside words
    w = re.sub(r"^[^A-Za-z0-9']+|[^A-Za-z0-9']+$", "", tok)
    return w


def word_timings(line, a, sr, t0):
    """Distribute the clip [t0, t0+dur] over the words of `line`.

    Each word gets weight = 0.55*syllables + 0.06*chars + 0.25. Punctuation
    after a word adds a pause weight (comma .5, period/?/! .8, ellipsis 1.2).
    Where the audio has clear internal silences and their number matches the
    number of phrase breaks, phrase boundaries snap to them (phrase-level
    alignment), then words are distributed inside each phrase.
    """
    dur = len(a) / sr
    toks = line.split()
    words = []
    for tok in toks:
        w = clean_word(tok)
        if not w:
            continue
        pause = 0.0
        if tok.endswith("..."):
            pause = 1.2
        elif tok[-1] in ".?!":
            pause = 0.8
        elif tok[-1] in ",;:":
            pause = 0.5
        weight = 0.55 * syllables(w) + 0.06 * len(w) + 0.25
        words.append({"w": w, "weight": weight, "pause": pause})
    if not words:
        return []

    # phrase split at words carrying a pause (except the last word)
    phrases, cur = [], []
    for i, wd in enumerate(words):
        cur.append(wd)
        if wd["pause"] > 0 and i < len(words) - 1:
            phrases.append(cur)
            cur = []
    if cur:
        phrases.append(cur)

    pauses = internal_pauses(a, sr)
    nb = len(phrases) - 1
    spans = None
    if nb > 0 and len(pauses) >= nb:
        # choose the nb longest pauses, in time order
        best = sorted(sorted(pauses, key=lambda p: p[1] - p[0], reverse=True)[:nb])
        # sanity: must be in order relative to proportional expectations
        spans = []
        s = 0.0
        for (ps, pe) in best:
            spans.append((s, ps))
            s = pe
        spans.append((s, dur))
        if any(e - st < 0.12 for st, e in spans):
            spans = None
    out = []
    if spans is not None:
        for ph, (ps, pe) in zip(phrases, spans):
            tot = sum(w["weight"] for w in ph)
            t = ps
            for w in ph:
                d = (pe - ps) * w["weight"] / tot
                out.append({"w": w["w"], "start": round(t0 + t, 3), "end": round(t0 + t + d, 3)})
                t += d
    else:
        tot = sum(w["weight"] + w["pause"] for w in words[:-1]) + words[-1]["weight"]
        t = 0.0
        for i, w in enumerate(words):
            d = dur * w["weight"] / tot
            out.append({"w": w["w"], "start": round(t0 + t, 3), "end": round(t0 + t + d, 3)})
            t += d
            if i < len(words) - 1:
                t += dur * w["pause"] / tot
    return out


def layout(shots, clips, gap, beat_scale):
    t = 0.0
    res = []
    for i, sh in enumerate(shots):
        sid = sh["id"]
        if sid == "s25" or not sh.get("line"):
            res.append({"id": sid, "env": sh["env"], "start": t, "end": t + CARD_DUR, "line": "",
                        "audioStart": None, "audioEnd": None, "words": []})
            t += CARD_DUR
            continue
        start = t
        lead = FIRST_LEAD if i == 0 else LEAD
        lead += BEATS_HEAD.get(sid, 0.0) * beat_scale
        a_start = start + lead
        a_dur = clips[sid][2]
        a_end = a_start + a_dur
        end = a_end + gap + BEATS_TAIL.get(sid, 0.0) * beat_scale
        end = max(end, start + MIN_SHOT)
        res.append({"id": sid, "env": sh["env"], "start": start, "end": end, "line": sh["line"],
                    "audioStart": a_start, "audioEnd": a_end})
        t = end
    return res, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=None, help="force TTS speed")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    script = json.load(open(os.path.join(ROOT, "story", "script.json")))
    fmt = script["format"]
    shots = script["shots"]
    voice = args.voice

    speeds = [args.speed] if args.speed else [0.96, 1.0, 0.92, 1.04, 1.08]
    chosen = None
    for speed in speeds:
        clips = {}
        for sh in shots:
            if not sh.get("line"):
                continue
            a, sr, chunks = synth_line(sh["line"], voice, speed, args.force)
            clips[sh["id"]] = (a, sr, len(a) / sr, chunks)
        speech = sum(c[2] for c in clips.values())
        n_lines = len(clips)
        beats = sum(BEATS_TAIL.values()) + sum(BEATS_HEAD.values())
        fixed = CARD_DUR + FIRST_LEAD + LEAD * (n_lines - 1)
        # solve for gap with beats at scale 1, then adjust beats to stay in range
        for beat_scale in (1.0, 1.2, 0.8, 1.4, 0.6, 1.6):
            # binary search gap so total == TARGET (MIN_SHOT makes it non-linear)
            lo, hi = 0.0, 2.0
            for _ in range(60):
                mid = (lo + hi) / 2
                _, tot = layout(shots, clips, mid, beat_scale)
                if tot < TARGET:
                    lo = mid
                else:
                    hi = mid
            gap = (lo + hi) / 2
            if GAP_MIN <= gap <= GAP_MAX:
                chosen = (speed, beat_scale, gap, clips)
                break
        print(f"speed {speed}: speech {speech:.2f}s gap {gap:.3f} (beats x{beat_scale})", file=sys.stderr)
        if chosen:
            break
    if not chosen:
        print("WARNING: could not fit target with gaps in range; using last", file=sys.stderr)
        chosen = (speed, beat_scale, gap, clips)
    speed, beat_scale, gap, clips = chosen
    lay, total = layout(shots, clips, gap, beat_scale)

    # build narration track
    os.makedirs(os.path.join(ROOT, "build", "lines"), exist_ok=True)
    n_total = int(math.ceil(total * SR_OUT)) + SR_OUT // 2
    mix = np.zeros(n_total, np.float32)
    for sh in lay:
        if sh["audioStart"] is None:
            continue
        a, sr, _, chunks = clips[sh["id"]]
        a48 = resample_poly(a, SR_OUT, sr).astype(np.float32)
        sf.write(os.path.join(ROOT, "build", "lines", sh["id"] + ".wav"), a48, SR_OUT, subtype="PCM_16")
        s = int(round(sh["audioStart"] * SR_OUT))
        mix[s:s + len(a48)] += a48
        sh["words"] = []
        for txt, cs, ce in chunks:
            seg = a[int(cs * sr):int(ce * sr)]
            sh["words"] += word_timings(txt, seg, sr, sh["audioStart"] + cs)
    peak = float(np.abs(mix).max())
    gain = min(1.0, 0.89 / peak) if peak > 0 else 1.0  # keep headroom (~-1 dBFS)
    mix *= gain
    mix = mix[: int(round(total * SR_OUT))]
    sf.write(os.path.join(ROOT, "build", "narration.wav"), mix, SR_OUT, subtype="PCM_16")

    def r(x):
        return None if x is None else round(x, 3)
    out = {
        "fps": fmt["fps"], "width": fmt["width"], "height": fmt["height"],
        "duration": round(total, 3),
        "voice": voice, "ttsSpeed": speed, "gap": round(gap, 3), "beatScale": beat_scale,
        "shots": [{"id": s["id"], "env": s["env"], "start": r(s["start"]), "end": r(s["end"]),
                   "line": s["line"], "audioStart": r(s["audioStart"]), "audioEnd": r(s["audioEnd"]),
                   "words": s["words"]} for s in lay],
    }
    # make shot boundaries exactly contiguous after rounding
    for i in range(len(out["shots"]) - 1):
        out["shots"][i]["end"] = out["shots"][i + 1]["start"]
    out["shots"][-1]["end"] = out["duration"]
    json.dump(out, open(os.path.join(ROOT, "build", "timeline.json"), "w"), indent=1)
    print(f"voice={voice} speed={speed} gap={gap:.3f} beats x{beat_scale} total={total:.3f}s peak={peak:.3f}", file=sys.stderr)
    for s in out["shots"]:
        print(f"  {s['id']} {s['start']:7.3f} {s['end']:7.3f} ({s['end']-s['start']:.2f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
