"""Chooses among the takes of clone.py: the liveliest one of those in which Whisper hears every word.

pick.py            -> build/edits/fischer-story/voice_clone/<sentence>.wav, picks.json, and again.txt: sentences without a good take, for clone.py --more
pick.py sample     about 20 s of the opening -> edits/private/fischer-story_voice_clone_sample_lively.wav

A take is out when a word is wrong, when it is far too long or short, has a hole of more than .75 s, or is much louder, softer, higher or lower than the others.
Lively = how far the pitch moves; more than MOST semitones between low and high is theatre and is out too."""
import json
import re
import sys

import numpy as np
import soundfile as sf

import story as S
import timing
import voice as V

sys.path.insert(0, str(V.ROOT))
from engine.asr import edit_distance                    # noqa: E402

DIR = V.BUILD / "voice_clone"
MOST = 15.0
# the same sound, spelled in another way by Whisper
SAME = [("fischer", "fisher"), ("spassky", "spasky"), ("spaskey", "spasky"), ("petrosion", "petrosian"), ("petrossian", "petrosian"), ("larson", "larsen"), ("taymanov", "taimanov"), ("taimonov", "taimanov"),
        ("timanov", "taimanov"), ("karpav", "karpov"), ("carpov", "karpov"), ("anatoli", "anatoly"), ("borys", "boris"), ("centre", "center"), ("hecameforth", "hecamefourth"), ("hecame4th", "hecamefourth"),
        ("petrosyan", "petrosian"), ("knight", "night")]
WORDS = {"1st": "first", "2nd": "second", "3rd": "third", "11th": "eleventh"}


def key(s):
    s = re.sub(r"\b(1st|2nd|3rd|11th)\b", lambda m: WORDS[m[0]], s.lower().replace("&", " and "))
    s = re.sub(r"\b(\d)-(\d)\b", r"\1 to \2", s)
    s = re.sub(r"nineteen (forty|sixty|seventy|ninety)[ -](two|five|eight)|nineteen seventy|two thousand and eight", lambda m: {"nineteen seventy": "1970", "two thousand and eight": "2008"}.get(m[0]) or
               "19" + {"forty": "4", "sixty": "6", "seventy": "7", "ninety": "9"}[m[1]] + {"two": "2", "five": "5", "eight": "8"}[m[2]], s)
    s = V.norm(s)
    for a, b in SAME:
        s = s.replace(a, b)
    return s


def pitch(x):
    """semitones over 100 Hz of the voiced parts"""
    import librosa
    y = librosa.resample(x, orig_sr=V.SR, target_sr=16000)
    p, on, _ = librosa.pyin(y, fmin=60, fmax=350, sr=16000, frame_length=1024, hop_length=160)
    if on.sum() < 8:                                    # one short word can be almost without voice
        return np.array([np.nan])
    s = 12 * np.log2(p[on] / 100)
    return s[(s > np.median(s) - 10) & (s < np.median(s) + 12)]


def judge(q, f):
    x = sf.read(str(f))[0]
    want, heard = key(q), V.hear(x)
    if key(heard) != want:                              # a second hearing, as it sounds in the mix
        h2 = V.hear(V.polish(x))
        if edit_distance(key(h2), want) < edit_distance(key(heard), want):
            heard = h2
    e = np.sqrt((x[:len(x) // 960 * 960].reshape(-1, 960) ** 2).mean(1))
    hole = run = 0
    for z in e < np.percentile(e, 90) * .04:
        run = run + 1 if z else 0
        hole = max(hole, run * .02)
    s = pitch(x)
    return dict(take=f.parent.name, heard=heard, off=edit_distance(key(heard), want), d=round(len(x) / V.SR, 3), hole=round(hole, 2), level=round(float(20 * np.log10(np.percentile(e, 90) + 1e-9)), 1),
                high=round(float(np.median(s)), 2), std=round(float(np.nan_to_num(s.std())), 2), span=round(float(np.nan_to_num(np.percentile(s, 95) - np.percentile(s, 5))), 1))


def main():
    L = list(dict.fromkeys(q for b in S.BEATS for q in b.sentences()))
    old = json.load(open(DIR / "judged.json")) if (DIR / "judged.json").exists() else {}
    R = {}
    for q in L:
        for f in sorted(DIR.glob(f"take*/{V.path(q).name}")):
            k = f"{f.parent.name}|{q}"
            old[k] = old.get(k) or judge(q, f)
            old[k]["off"] = edit_distance(key(old[k]["heard"]), key(q))
            R.setdefault(q, []).append(old[k])
        (DIR / "judged.json").write_text(json.dumps(old, indent=0, ensure_ascii=False))
    A = [r for v in R.values() for r in v]
    rate = np.median([r["d"] / timing.PACE[q] for q, v in R.items() for r in v])
    level, high = np.median([r["level"] for r in A]), np.nanmedian([r["high"] for r in A])

    no = json.load(open(DIR / "refused.json")) if (DIR / "refused.json").exists() else []         # ["take0|sentence", ..]: passed here but not understood in the finished mix

    def why(q, r):
        if f"{r['take']}|{q}" in no:
            return ["refused"]
        p = r["d"] / (timing.PACE[q] * rate)
        return [n for n, c in (("words", r["off"]), ("long", p > 1.4 and r["d"] - timing.PACE[q] * rate > .5), ("short", p < .62), ("hole", r["hole"] > .75), ("level", abs(r["level"] - level) > 5.5),
                               ("pitch", abs(r["high"] - high) > 4.5), ("theatre", r["span"] > MOST)) if c]
    picks, again = {}, []
    for q in L:
        good = [r for r in R.get(q, []) if not why(q, r)]
        if good:
            picks[q] = max(good, key=lambda r: r["std"] / 3 + r["span"] / 10)
        else:
            again.append(q)
            for r in R.get(q, []):
                print("+".join(why(q, r)), r, "|", q)
            if R.get(q):                                # the least bad one stands in until there is a better one
                picks[q] = min(R[q], key=lambda r: (r["off"], len(why(q, r)), -r["std"]))
        if q in picks:
            x, sr = sf.read(str(DIR / picks[q]["take"] / V.path(q).name))
            g = float(np.clip(.75 * (level - picks[q]["level"]), -4, 4))                    # every take has its own loudness: bring them together, not all the way
            sf.write(str(DIR / V.path(q).name), (x * 10 ** (g / 20)).astype(np.float32), sr, subtype="FLOAT")
    (DIR / "picks.json").write_text(json.dumps(picks, indent=1, ensure_ascii=False))
    (DIR / "again.txt").write_text("\n".join(again) + "\n")
    m = lambda n, v: round(float(np.mean([r[n] for r in v])), 2)
    print(f"{len(picks)} of {len(L)} sentences, {len(A)} takes, {len(again)} need another one; {rate:.3f} times as long as Kokoro")
    print("all takes: pitch movement", m("std", A), "span", m("span", A), " picked:", m("std", picks.values()), m("span", picks.values()))


def sample():
    V.use_clone()
    x = []
    for q in dict.fromkeys(q for b in S.BEATS for q in b.sentences()):
        x += [V.say(q), np.zeros(int(.42 * V.SR))]
        if sum(map(len, x)) > 19 * V.SR:
            break
    x = V.polish(np.concatenate(x))
    f = V.ROOT / "edits/private/fischer-story_voice_clone_sample_lively.wav"
    sf.write(str(f), (x * .82 / np.abs(x).max()).astype(np.float32), V.SR, subtype="PCM_16")
    print(f, round(len(x) / V.SR, 1), "s")


if __name__ == "__main__":
    sample() if sys.argv[1:] == ["sample"] else main()
