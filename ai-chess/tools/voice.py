"""Character voices: Kokoro TTS with engine word timings + per-character processing.

    synth_line(text, character, speed=None, emphasis=(), stretch=1.0) -> Line(audio48k mono, words, meta)
    fit_line(text, character, target, ...)                            -> Line fitted to `target` seconds

Pipeline per line
  1. Kokoro (patched ONNX that also returns the duration predictor) -> 24 kHz audio + per-phoneme times.
     Phoneme groups between spaces = words. Words come straight from the engine (25 ms frames),
     so captions are exact by construction; tools/verify_timing.py cross-checks with a CTC aligner.
  2. Praat PSOLA (parselmouth): pitch shift (semitones), pitch-range scaling (more animated delivery),
     optional formant shift (Change gender), emphasis (pitch lift + gain on chosen words), and a
     uniform duration factor for micro time-fitting. Uniform => word times scale exactly.
  3. 48 kHz, EQ (HPF, mud cut, presence, air exciter), optional colour, compressor, de-click,
     loudness-normalised to -16 LUFS. Room reverb is applied on the dialogue bus (build_audio.py).
"""
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AUDIO_DIR, CACHE, SR, kokoro_paths, load_json, lufs, resample  # noqa: E402

KSR = 24000
VOICES_JSON = os.path.join(AUDIO_DIR, "voices.json")
_K = None


def kokoro():
    global _K
    if _K is None:
        import logging
        logging.getLogger("kokoro_onnx").setLevel(logging.ERROR)
        from kokoro_onnx import Kokoro
        m, v = kokoro_paths()
        _K = Kokoro(m, v)
        assert _K.has_timings, "patched kokoro model must expose durations"
    return _K


def characters():
    """Character configs; an entry with "base": "<other>" inherits that entry and overrides keys."""
    ch = load_json(VOICES_JSON)["characters"]
    out = {}
    for k, v in ch.items():
        if "base" in v:
            b = dict(ch[v["base"]]); b.update({kk: vv for kk, vv in v.items() if kk != "base"}); v = b
        out[k] = v
    return out


# ---------------------------------------------------------------- text <-> words
WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-]*")


def text_words(text):
    """Caption words in order (punctuation stripped, apostrophes/hyphens kept)."""
    return [m.group(0).replace("’", "'") for m in WORD_RE.finditer(text)]


def _phon_groups(timings):
    """Split phoneme timings at spaces -> [(phonemes, start, end)] (stress/punct excluded from the span)."""
    groups, cur = [], []
    for t in timings:
        if t.phoneme == " ":
            if cur:
                groups.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        sounding = [t for t in g if t.phoneme not in ".,!?;:—…\"'()" and t.end > t.start]
        if not sounding:
            continue
        out.append(("".join(t.phoneme for t in g), sounding[0].start, sounding[-1].end))
    return out


def engine_words(text, timings, lang):
    """Map the engine's phoneme-word groups onto the caption words of `text`.
    espeak can turn one written word into several phoneme words ("e4" -> "ee four"), so each
    written word is phonemized alone to learn how many groups it owns. Returns None on mismatch."""
    K = kokoro()
    groups = _phon_groups(timings)
    words = text_words(text)
    counts = []
    for w in words:
        ph = K.tokenizer.phonemize(w, lang).strip()
        counts.append(max(1, len([p for p in ph.split(" ") if p.strip(" .,!?")])))
    if sum(counts) != len(groups):
        return None
    out, i = [], 0
    for w, c in zip(words, counts):
        g = groups[i:i + c]
        out.append({"w": w, "start": g[0][1], "end": g[-1][2]})
        i += c
    return out


# Kokoro's duration frames sit ENGINE_LAG later than the sound (measured against wav2vec2 CTC
# alignment and the energy onset over many lines, see tools/verify_timing.py), and the last
# phoneme's duration includes the trailing silence. Both are corrected here.
ENGINE_LAG = 0.030


def calibrate_engine_words(words, a, sr=KSR):
    out = [{"w": w["w"], "start": max(0.0, w["start"] - ENGINE_LAG), "end": max(0.0, w["end"] - ENGINE_LAG)} for w in words]
    env = np.sqrt(np.convolve(a ** 2, np.ones(120) / 120, mode="same"))
    db = 20 * np.log10(env / (env.max() + 1e-12) + 1e-12)
    loud = np.where(db > -32)[0]
    if len(loud):
        e_end = loud[-1] / sr + 0.02
        out[-1]["end"] = max(out[-1]["start"] + 0.05, min(out[-1]["end"], e_end))
    for i in range(len(out) - 1):  # never overlap the next word
        out[i]["end"] = min(out[i]["end"], out[i + 1]["start"])
    return out


# ---------------------------------------------------------------- raw TTS (cached)
def tts_raw(text, voice, lang, speed, sentence_pause=0.0, clause_pause=0.0):
    """Kokoro at 24 kHz + engine word timings (seconds from clip start). Cached on disk."""
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha1(f"v4|{voice}|{lang}|{speed:.4f}|{sentence_pause}|{clause_pause}|{text}".encode()).hexdigest()[:20]
    wp, jp = os.path.join(CACHE, key + ".wav"), os.path.join(CACHE, key + ".json")
    if os.path.exists(wp) and os.path.exists(jp):
        a, _ = sf.read(wp, dtype="float64")
        return a, json.load(open(jp))
    K = kokoro()
    a, sr, tim = K.create_timed(text, voice=voice, speed=float(speed), lang=lang,
                                sentence_pause=sentence_pause, clause_pause=clause_pause)
    assert sr == KSR
    a = np.asarray(a, dtype=np.float64)
    words = engine_words(text, tim, lang)
    if words is None:  # fall back to CTC forced alignment on the audio itself
        from align import ctc_align
        words = ctc_align(a, KSR, text_words(text))
        words = [dict(w, src="ctc") for w in words]
    else:
        words = calibrate_engine_words(words, a)
    sf.write(wp, a, KSR, subtype="FLOAT")
    json.dump(words, open(jp, "w"))
    return a, words


# ---------------------------------------------------------------- Praat processing
def _praat_pass(a, sr, cfg, emphasis_spans, stretch):
    """One PSOLA pass: pitch shift / range / formant / emphasis / uniform duration factor."""
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(a, sr)
    st = float(cfg.get("pitch_st", 0.0))
    rng_k = float(cfg.get("range", 1.0))
    formant = float(cfg.get("formant", 1.0))
    floor, ceil = cfg.get("pitch_floor", 60), cfg.get("pitch_ceil", 500)
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceil)
    f = pitch.selected_array["frequency"]
    f = f[f > 0]
    med = float(np.median(f)) if len(f) else 150.0
    new_med = med * 2 ** (st / 12)
    if abs(formant - 1.0) > 1e-3:
        snd = call(snd, "Change gender", floor, ceil, formant, new_med, rng_k, 1.0)
        st, rng_k, med = 0.0, 1.0, new_med
    need = abs(st) > 1e-3 or abs(rng_k - 1) > 1e-3 or emphasis_spans or abs(stretch - 1) > 1e-4
    if not need:
        return snd.values[0].astype(np.float64)
    man = call(snd, "To Manipulation", 0.01, floor, ceil)
    pt = call(man, "Extract pitch tier")
    if abs(st) > 1e-3 or abs(rng_k - 1) > 1e-3:
        call(pt, "Formula", f"{new_med} * (self / {med}) ^ {rng_k}")
    for (s, e, lift) in emphasis_spans:
        call(pt, "Formula", f"if x >= {s} and x <= {e} then self * {lift} else self fi")
    call([pt, man], "Replace pitch tier")
    if abs(stretch - 1) > 1e-4:
        dt = call(man, "Extract duration tier")
        call(dt, "Add point", 0.0, stretch)
        call(dt, "Add point", snd.duration, stretch)
        call([dt, man], "Replace duration tier")
    out = call(man, "Get resynthesis (overlap-add)")
    return out.values[0].astype(np.float64)


# ---------------------------------------------------------------- tone chain (48 kHz)
def _shelf(x, fc, gain_db, kind):
    """RBJ shelving biquad."""
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * fc / SR
    cw, sw = np.cos(w), np.sin(w)
    al = sw / 2 * np.sqrt(2)
    if kind == "low":
        b = [A * ((A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * al), 2 * A * ((A - 1) - (A + 1) * cw),
             A * ((A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * al)]
        a = [(A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * al, -2 * ((A - 1) + (A + 1) * cw),
             (A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * al]
    else:
        b = [A * ((A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * al), -2 * A * ((A - 1) + (A + 1) * cw),
             A * ((A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * al)]
        a = [(A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * al, 2 * ((A - 1) - (A + 1) * cw),
             (A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * al]
    return signal.lfilter(np.array(b) / a[0], np.array(a) / a[0], x)


def _peq(x, fc, gain_db, q=1.0):
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * fc / SR
    al = np.sin(w) / (2 * q)
    b = [1 + al * A, -2 * np.cos(w), 1 - al * A]
    a = [1 + al / A, -2 * np.cos(w), 1 - al / A]
    return signal.lfilter(np.array(b) / a[0], np.array(a) / a[0], x)


def eq(x, cfg):
    x = signal.sosfilt(signal.butter(2, cfg.get("hpf", 85), "high", fs=SR, output="sos"), x)
    for band in cfg.get("eq", []):  # [freq, gain_db, q]
        x = _peq(x, band[0], band[1], band[2] if len(band) > 2 else 1.0)
    x = _shelf(x, 9000, cfg.get("air_db", 2.0), "high")
    # Kokoro stops at 12 kHz: a gentle exciter adds a little 12-16 kHz sheen from 3-6 kHz content
    ex = cfg.get("exciter", 0.10)
    if ex > 0:
        h = signal.sosfilt(signal.butter(2, 3500, "high", fs=SR, output="sos"), x)
        h = np.tanh(6 * h / (np.abs(h).max() + 1e-9))
        h = signal.sosfilt(signal.butter(4, 11000, "high", fs=SR, output="sos"), h)
        x = x + ex * h * np.abs(x).max()
    return x


def colour(x, kind):
    """Optional character colour. The reference voices are clean, so default is none."""
    if not kind:
        return x
    if kind == "digital":  # very light: 2 kHz-band ring shimmer + 12-bit-ish grain on the top band only
        t = np.arange(len(x)) / SR
        band = signal.sosfilt(signal.butter(2, [1800, 6000], "band", fs=SR, output="sos"), x)
        rm = band * np.sin(2 * np.pi * 70 * t)
        return x + 0.12 * rm
    if kind == "radio":
        return signal.sosfilt(signal.butter(2, [300, 5000], "band", fs=SR, output="sos"), x) * 1.4
    return x


def compress(x, thr_db=-20.0, ratio=3.5, att=0.003, rel=0.08, knee=6.0):
    """Feed-forward peak compressor (64-sample blocks, soft knee)."""
    n = len(x)
    nb = -(-n // 64)
    pk = np.abs(np.pad(x, (0, nb * 64 - n))).reshape(nb, 64).max(axis=1)
    ca, cr = np.exp(-64 / (att * SR)), np.exp(-64 / (rel * SR))
    env = np.empty(nb)
    e = 0.0
    for i, p in enumerate(pk):
        c = ca if p > e else cr
        e = c * e + (1 - c) * p
        env[i] = e
    ldb = 20 * np.log10(np.repeat(env, 64)[:n] + 1e-9)
    over = ldb - thr_db
    gdb = np.where(over <= -knee / 2, 0.0,
                   np.where(over >= knee / 2, -over * (1 - 1 / ratio),
                            -(1 - 1 / ratio) * (over + knee / 2) ** 2 / (2 * knee)))
    gdb = signal.lfilter([1 - 0.995], [1, -0.995], gdb)
    return x * 10 ** (gdb / 20)


def tone_chain(a24, cfg):
    x = resample(a24, KSR, SR)
    x = eq(x, cfg)
    x = colour(x, cfg.get("colour"))
    x = compress(x, cfg.get("comp_thr", -20.0), cfg.get("comp_ratio", 3.5))
    L = lufs(x)
    x = x * 10 ** ((-16.0 - L) / 20)
    pk = np.abs(x).max()
    if pk > 0.95:
        x *= 0.95 / pk
    f = int(0.004 * SR)
    x[:f] *= np.linspace(0, 1, f)
    x[-f:] *= np.linspace(1, 0, f)
    return x


# ---------------------------------------------------------------- public API
@dataclass
class Line:
    audio: np.ndarray            # 48 kHz mono float64, trimmed (word 0 starts ~lead_in)
    words: list                  # [{w,start,end}] seconds from clip start
    meta: dict = field(default_factory=dict)

    @property
    def dur(self):
        return len(self.audio) / SR


def _trim24(a, words, pad=0.03):
    """Trim to [first word start - pad, last word end + tail] using the engine times."""
    s = max(0.0, words[0]["start"] - pad)
    e = min(len(a) / KSR, words[-1]["end"] + 0.06)
    seg = a[int(s * KSR):int(e * KSR)]
    w2 = [{"w": w["w"], "start": w["start"] - s, "end": w["end"] - s} for w in words]
    return seg, w2


def synth_line(text, character, speed=None, emphasis=(), stretch=1.0, split_gap=None, keep_words=None):
    cfg = characters()[character]
    sp = float(speed if speed is not None else cfg["speed"])
    # " / " in a line = hard split: parts are synthesized separately and joined with an exact gap
    parts = [p.strip() for p in text.split(" / ") if p.strip()]
    gap = float(cfg.get("split_gap", 0.16)) if split_gap is None else float(split_gap)
    segs, words, t = [], [], 0.0
    for i, part in enumerate(parts):
        a, w = tts_raw(part, cfg["voice"], cfg.get("lang", "en-us"), sp,
                       cfg.get("sentence_pause", 0.0), cfg.get("clause_pause", 0.0))
        a, w = _trim24(a, w)
        if i:
            z = np.zeros(int(gap * KSR))
            segs.append(z)
            t += len(z) / KSR
        segs.append(a)
        words += [{"w": x["w"], "start": x["start"] + t, "end": x["end"] + t} for x in w]
        t += len(a) / KSR
    a = np.concatenate(segs)
    if keep_words and keep_words < len(words):
        # synthesized with extra trailing words (better final-word articulation); cut them off
        nxt = words[keep_words]["start"]
        cut = min(words[keep_words - 1]["end"] + 0.04, nxt + 0.01)
        a = a[: int(cut * KSR)].copy()
        f = int(0.03 * KSR)
        a[-f:] *= np.linspace(1, 0, f)
        words = words[:keep_words]
        words[-1]["end"] = min(words[-1]["end"], cut)
    emph = []
    em = {e.lower() for e in emphasis}
    for w in words:
        if w["w"].lower() in em:
            emph.append((w["start"], w["end"], cfg.get("emph_lift", 1.10)))
    y = _praat_pass(a, KSR, cfg, emph, stretch)
    words = [{"w": w["w"], "start": round(w["start"] * stretch, 4), "end": round(w["end"] * stretch, 4)} for w in words]
    y = tone_chain(y, cfg)
    if emph:  # +2 dB on emphasised words (smooth 15 ms ramps)
        g = np.ones(len(y))
        r = int(0.015 * SR)
        for w in words:
            if w["w"].lower() in em:
                s, e = int(w["start"] * SR), int(w["end"] * SR)
                g[s:e] = 10 ** (2 / 20)
        g = np.convolve(g, np.ones(r) / r, mode="same")
        y = y * g
        y *= min(1.0, 0.97 / np.abs(y).max())
    return Line(y, words, {"character": character, "voice": cfg["voice"], "speed": sp, "stretch": stretch,
                           "emphasis": list(emphasis), "text": text})


def speech_span(line):
    return line.words[-1]["end"] - line.words[0]["start"]


def fit_line(text, character, target, emphasis=(), max_stretch=0.10, speed_range=None, tol=0.02, split_gap=None, keep_words=None):
    """Fit the spoken span (first word start -> last word end) to `target` seconds.
    1) search Kokoro speed within the character's range (prosody stays natural),
    2) PSOLA-stretch the remainder if within +/- max_stretch (inaudible for speech up to ~10 %).
    Returns (Line, report). report['ok'] False when it cannot fit."""
    cfg = characters()[character]
    lo, hi = speed_range or cfg.get("speed_range", [cfg["speed"] * 0.8, cfg["speed"] * 1.3])
    hist = {}

    def run(v):
        v = float(np.clip(v, lo, hi))
        key = round(v, 4)
        if key not in hist:
            ln_ = synth_line(text, character, speed=v, emphasis=emphasis, split_gap=split_gap, keep_words=keep_words)
            hist[key] = (speech_span(ln_), ln_)
        return key, hist[key][0]

    sp, span = run(cfg["speed"])
    for _ in range(7):
        if abs(span - target) / target < tol:
            break
        # secant on the two nearest observations (span ~ 1/speed), else proportional step
        pts = sorted(hist.items(), key=lambda kv: abs(kv[1][0] - target))[:2]
        if len(pts) == 2 and abs(pts[0][1][0] - pts[1][1][0]) > 1e-3:
            (v1, (s1, _)), (v2, (s2, _)) = pts
            inv = 1 / v1 + (target - s1) * (1 / v2 - 1 / v1) / (s2 - s1)
            new = 1 / inv if inv > 0 else sp * span / target
        else:
            new = sp * span / target
        if abs(np.clip(new, lo, hi) - sp) < 1e-3:
            break
        sp, span = run(new)
    # choose the observation needing the least stretch (prefer not longer than target)
    sp = min(hist, key=lambda v: abs(np.log(target / hist[v][0])) + (0.02 if hist[v][0] > target else 0))
    span, ln = hist[sp]
    st = target / span
    ok = True
    note = ""
    if abs(st - 1) > max_stretch:
        ok = False
        note = f"needs stretch x{st:.3f} beyond +/-{max_stretch:.0%} at speed {sp:.3f} (range {lo}-{hi})"
        st = float(np.clip(st, 1 - max_stretch, 1 + max_stretch))
    if abs(st - 1) > 0.002:
        ln = synth_line(text, character, speed=sp, emphasis=emphasis, stretch=st, split_gap=split_gap, keep_words=keep_words)
    hist_list = [(k, round(v[0], 3)) for k, v in hist.items()]
    rep = {"ok": ok, "speed": round(sp, 4), "stretch": round(st, 4), "target": round(target, 3),
           "result": round(speech_span(ln), 3), "search": hist_list, "note": note}
    ln.meta.update(fit=rep)
    return ln, rep


# ---------------------------------------------------------------- anchors (word starts on given times)
def _psola_stretch(x, factor, sr=SR):
    if abs(factor - 1) < 1e-3 or len(x) < int(0.03 * sr):
        return x
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sr)
    out = call(snd, "Lengthen (overlap-add)", 60, 500, float(factor))
    return out.values[0].astype(np.float64)


def warp_line(line, anchors, s_min=0.72, s_max=1.18):
    """Move chosen words so they START at given times (seconds relative to word 0's start).
    anchors: {word_index: t_rel} (word 0 is implicitly 0). Each stretch between anchors is a
    PSOLA time-scale (s_min..s_max); any time still missing is inserted as silence in the gap
    right before the anchored word (a dramatic pause). Returns (Line, report)."""
    w = line.words
    t0 = w[0]["start"]
    anc = sorted([(0, 0.0)] + [(int(i), float(t)) for i, t in anchors.items() if int(i) > 0])
    idx = [i for i, _ in anc]
    T = [t for _, t in anc]
    # cut points: middle of the gap before each anchored word (k>0); segment 0 starts at clip start
    cuts = [0.0] + [(w[i - 1]["end"] + w[i]["start"]) / 2 for i in idx[1:]] + [len(line.audio) / SR]
    a = [w[i]["start"] - cuts[k] for k, i in enumerate(idx)]  # anchor offset inside its segment
    # desired scale per segment between anchors
    s = []
    for k in range(len(idx)):
        if k + 1 < len(idx):
            orig = w[idx[k + 1]]["start"] - w[idx[k]]["start"]
            s.append(float(np.clip((T[k + 1] - T[k]) / orig, s_min, s_max)))
        else:
            s.append(1.0)
    ok, notes = True, []
    sil = [0.0] * len(idx)
    for _ in range(3):  # refine s so the silences are >= 0
        O = t0 - a[0] * s[0] + a[0] * s[0]  # output start of segment 0 = clip start (word0 at t0*s0)
        O = 0.0
        pos0 = a[0] * s[0]
        for k in range(len(idx) - 1):
            seg = (cuts[k + 1] - cuts[k]) * s[k]
            need = (T[k + 1] + pos0) - a[k + 1] * s[k + 1] - O - seg
            if need < 0 and s[k] > s_min + 1e-6:
                s[k] = max(s_min, s[k] + need / (cuts[k + 1] - cuts[k]))
                seg = (cuts[k + 1] - cuts[k]) * s[k]
                need = (T[k + 1] + pos0) - a[k + 1] * s[k + 1] - O - seg
            sil[k] = max(0.0, need)
            if need < -0.012:
                ok = False
                notes.append(f"word {idx[k+1]} '{w[idx[k+1]]['w']}' lands {-need*1000:.0f} ms late")
            O += seg + sil[k]
    parts, words = [], []
    O = 0.0
    for k in range(len(idx)):
        x = line.audio[int(cuts[k] * SR):int(cuts[k + 1] * SR)]
        y = _psola_stretch(x, s[k])
        lo = w[idx[k]]["start"] if k else -1e9
        hi = w[idx[k + 1]]["start"] if k + 1 < len(idx) else 1e9
        for ww in w:
            if lo - 1e-9 <= ww["start"] < hi or (k == 0 and ww["start"] < hi and not words):
                pass
        for j, ww in enumerate(w):
            if (k == 0 and j < (idx[1] if len(idx) > 1 else len(w))) or (k > 0 and idx[k] <= j < (idx[k + 1] if k + 1 < len(idx) else len(w))):
                words.append({"w": ww["w"], "start": round(O + (ww["start"] - cuts[k]) * s[k], 4),
                              "end": round(O + (ww["end"] - cuts[k]) * s[k], 4)})
        parts.append(y)
        O += len(y) / SR
        if sil[k] > 0:
            parts.append(np.zeros(int(round(sil[k] * SR))))
            O += int(round(sil[k] * SR)) / SR
    y = np.concatenate(parts)
    rep = {"ok": ok, "scales": [round(v, 3) for v in s], "pauses": [round(v, 3) for v in sil], "note": "; ".join(notes)}
    ln = Line(y, words, dict(line.meta, warp=rep))
    return ln, rep
