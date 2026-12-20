#!/usr/bin/env python3
"""Script -> dialogue stems + build/narration.wav + build/timeline.json.

    python3 tools/build_audio.py [--script story/script.json] [--no-whisper] [--strict]

Input = the master script (story/script.json): `lines` (id, speaker, text, start, end = the window
the line must sit in, optional word_starts), `shots` (fixed cut list), `overlay`, `outro_captions`.
Audio-side extras live in files we own:
  audio/line_overrides.json  per line id: tts_text (same words, different punctuation / " / " splits),
                             anchors {"word": abs_time}, emphasis [...], fill, speed_range, max_stretch
  audio/sfx_cues.json        SFX cue sheet (t may be seconds or a beat ref "b57", "bar14.3")
  audio/music_opts.json      options for audio/music.py (stops, dips, levels)
Fitting: natural delivery at the character's calibrated speed; if it does not fit the window (minus
end margin) -> Kokoro speed search inside the character's speed_range, then PSOLA micro-stretch
(<= max_stretch, default 10 %); if it is much shorter than the window it is slowed toward `fill` of the
window. Then anchors / word_starts are enforced by piecewise PSOLA + pauses (voice.warp_line).
Lines that cannot fit are reported (exit 2 with --strict). Schema of the output: tools/README.md.
"""
import argparse
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AUDIO_DIR, BUILD, ROOT, SR, load_json, lufs, save_json, write  # noqa: E402
from voice import fit_line, speech_span, synth_line, text_words, warp_line  # noqa: E402

REF_GRID = {"bpm": 101.636, "first_beat": 0.1876, "beats_per_bar": 4, "outro_start": 33.247}
END_MARGIN = 0.05   # last word must end this much before the window end
START_LEAD = 0.0    # first word starts this much after the window start (0 = on the cut)


def grid_info(g, duration):
    bpm = float(g.get("bpm", REF_GRID["bpm"]))
    per = 60.0 / bpm
    fb = float(g.get("first_beat", REF_GRID["first_beat"]))
    bpb = int(g.get("beats_per_bar", 4))
    beats, k = [], 0
    while fb + k * per <= duration + 1e-6:
        beats.append({"t": round(fb + k * per, 4), "i": k, "bar": k // bpb, "beat": k % bpb + 1})
        k += 1
    out_start = float(g.get("outro_start", REF_GRID["outro_start"]))
    return {"bpm": round(bpm, 3), "period": round(per, 6), "first_beat": fb, "beats_per_bar": bpb,
            "outro_start": out_start,
            "beats": beats, "downbeats": [b["t"] for b in beats if b["beat"] == 1],
            "outro_beats": [b for b in beats if b["t"] >= out_start - 1e-3],
            "eighths": [round(fb + j * per / 2, 4) for j in range(int((duration - fb) / (per / 2)) + 1)]}


def resolve_t(v, grid):
    """Seconds, or a beat reference: "b57" (beat index), "bar14" (downbeat), "bar14.3" (bar 14 beat 3),
    with an optional "+0.5"/"-0.25" in beats."""
    if v is None or isinstance(v, (int, float)):
        return v
    s = str(v).strip()
    off = 0.0
    for sign in "+-":
        i = s.rfind(sign)
        if i > 0:
            off, s = float(s[i:]), s[:i]
            break
    per, fb, bpb = grid["period"], grid["first_beat"], grid["beats_per_bar"]
    if s.startswith("bar"):
        p = s[3:].split(".")
        k = float(p[0]) * bpb + (float(p[1]) - 1 if len(p) > 1 else 0.0)
    elif s.startswith("b"):
        k = float(s[1:])
    else:
        return float(v)
    return round(fb + (k + off) * per, 4)


def room_reverb(x, wet_db=-21.0, rt60=0.32):
    """Short 'library' room on the dialogue bus (mono in, stereo out)."""
    from synth import make_ir, convolve_bus
    ir = make_ir(rt60, rt60 * 1.6, "dialog-room", predelay=0.008, width=0.8,
                 bands=[(150, 600, 1.0), (600, 2500, 0.85), (2500, 9000, 0.55)])
    st = np.vstack([x, x])
    return st + convolve_bus(st, ir) * 10 ** (wet_db / 20)


P_CENTER = 0.04  # perceived beat of a word sits ~40 ms after its onset


def beat_anchors(ln, at, L, ov, grid):
    """'beat': [words] -> anchor each word so its p-centre lands on the nearest grid eighth,
    only when that moves it <= beat_max (default 0.11 s) and the line still ends in its window."""
    want = ov.get("beat") or []
    if not want or not grid:
        return {}
    words = [w["w"].lower() for w in ln.words]
    t0 = ln.words[0]["start"]
    eighths = np.array(grid["eighths"])
    out, shift = {}, 0.0
    for wd in want:
        i = words.index(wd.lower())
        if i == 0:
            continue
        t = at + (ln.words[i]["start"] - t0) + shift
        e = eighths[np.argmin(abs(eighths - (t + P_CENTER)))]
        d = e - P_CENTER - t
        if abs(d) > float(ov.get("beat_max", 0.11)):
            continue
        end = at + (ln.words[-1]["end"] - t0) + shift + d
        if end > L["end"] - END_MARGIN + 0.03:
            continue
        out[i] = round(e - P_CENTER, 4)
        shift += d
    return out


def make_line(L, ov, grid=None):
    """Synthesize + fit + anchor one script line. Returns (Line, report)."""
    text = ov.get("tts_text", L["text"])
    cap = text_words(L["text"])
    assert len(text_words(text)) >= len(cap), f"{L['id']}: tts_text must have at least the caption's words (extra trailing words are synthesized then cut)"
    ch = ov.get("voice", L["speaker"])  # a voices.json variant of the speaker (e.g. claude_aside)
    at = L["start"] + START_LEAD
    T = (L["end"] - END_MARGIN) - at
    emph = ov.get("emphasis", [])
    kw = dict(emphasis=emph, split_gap=ov.get("split_gap"), keep_words=len(cap) if len(text_words(text)) > len(cap) else None)
    nat = synth_line(text, ch, speed=ov.get("speed"), **kw)
    S0 = speech_span(nat)
    fill = float(ov.get("fill", 0.80))
    rep = {"mode": "natural", "speed": nat.meta["speed"], "stretch": 1.0, "ok": True, "natural_span": round(S0, 3)}
    ln = nat
    anchors = ov.get("anchors") or {}
    if L.get("word_starts"):
        anchors = {i: t for i, t in enumerate(L["word_starts"])}
    if anchors:  # anchored lines: fit only if too long overall, then warp
        pass
    if S0 > T:
        ln, r = fit_line(text, ch, T, max_stretch=float(ov.get("max_stretch", 0.10)),
                         speed_range=ov.get("speed_range"), **kw)
        rep.update(mode="compress", **{k: r[k] for k in ("speed", "stretch", "ok", "note")})
    elif S0 < fill * T and not anchors:
        ln, r = fit_line(text, ch, fill * T, max_stretch=0.06, speed_range=ov.get("speed_range"), **kw)
        rep.update(mode="fill", speed=r["speed"], stretch=r["stretch"], ok=True)
        if speech_span(ln) > T:  # never trade a fill for an overrun
            ln, rep["mode"] = nat, "natural"
    if not anchors and ov.get("beat"):
        anchors = beat_anchors(ln, at, L, ov, grid)
        rep["beat"] = {ln.words[i]["w"]: t for i, t in anchors.items()}
    if anchors:
        words = [w["w"].lower() for w in ln.words]
        rel = {}
        for k, t in anchors.items():
            i = int(k) if str(k).isdigit() else words.index(str(k).lower())
            if i > 0:
                rel[i] = float(t) - at
        if rel:
            pre = ln
            ln, wr = warp_line(ln, rel)
            if rep.get("beat") is not None and (speech_span(ln) > T + 0.03 or not wr["ok"]):
                ln, wr, rep["beat"] = pre, {"ok": True, "note": "beat snap skipped (would overrun)"}, {}
            rep["warp"] = wr
            rep["ok"] = rep["ok"] and wr["ok"]
    for w, c in zip(ln.words, cap):  # captions always show the script's spelling
        w["w"] = c
    return ln, rep, at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default=os.path.join(ROOT, "story", "script.json"))
    ap.add_argument("--overrides", default=os.path.join(AUDIO_DIR, "line_overrides.json"))
    ap.add_argument("--cues", default=os.path.join(AUDIO_DIR, "sfx_cues.json"))
    ap.add_argument("--music-opts", default=os.path.join(AUDIO_DIR, "music_opts.json"))
    ap.add_argument("--no-whisper", action="store_true")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    sc = load_json(a.script)
    ovs = load_json(a.overrides) if os.path.exists(a.overrides) else {}
    duration = float(sc["duration"])
    mopts = load_json(a.music_opts) if os.path.exists(a.music_opts) else {}
    grid = grid_info(mopts.get("grid", {}), duration)
    shots = copy.deepcopy(sc["shots"])
    problems = []
    lines_dir = os.path.join(BUILD, "lines")
    os.makedirs(lines_dir, exist_ok=True)
    for f in os.listdir(lines_dir):
        if f.endswith(".wav"):
            os.remove(os.path.join(lines_dir, f))
    recs = []
    for L in sc["lines"]:
        ov = ovs.get(L["id"], {})
        ln, rep, at = make_line(L, ov, grid)
        if at - ln.words[0]["start"] < 0:  # line on the very first frame: keep the consonant pre-roll
            shift = ln.words[0]["start"] - at
            if ln.words[-1]["end"] + shift <= L["end"] - 0.01:
                at += shift
        off = at - ln.words[0]["start"]
        words = [{"w": w["w"], "start": round(w["start"] + off, 3), "end": round(w["end"] + off, 3),
                  "speaker": L["speaker"], "line": L["id"],
                  **({"emph": True} if w["w"].lower() in {e.lower() for e in ov.get("emphasis", [])} else {})}
                 for w in ln.words]
        gain = 10 ** (float(ov.get("gain_db", 0)) / 20)
        write(os.path.join(lines_dir, L["id"] + ".wav"), ln.audio * gain)
        r = {"id": L["id"], "speaker": L["speaker"], "text": L["text"], "window": [L["start"], L["end"]],
             "start": words[0]["start"], "end": words[-1]["end"], "clip_start": round(off, 4), "words": words,
             "fit": rep, "audio": ln.audio * gain}
        if r["start"] < L["start"] - 0.001 or r["start"] > L["start"] + 0.040:
            problems.append(f"{L['id']}: starts at {r['start']:.3f} (window {L['start']:.3f})")
        if r["end"] > L["end"] + 0.001:
            problems.append(f"{L['id']}: ends {r['end']:.3f} after window end {L['end']:.3f} ({rep.get('note', '')})")
        if not rep.get("ok", True):
            problems.append(f"{L['id']}: fit not clean: {rep}")
        if L.get("word_starts"):
            errs = [round(1000 * (w["start"] - t)) for w, t in zip(words, L["word_starts"])]
            r["word_start_err_ms"] = errs
            if max(abs(e) for e in errs) > 40:
                problems.append(f"{L['id']}: word_starts off by {errs} ms")
        recs.append(r)
    srt = sorted(recs, key=lambda r: r["start"])
    for p, q in zip(srt, srt[1:]):
        if q["start"] < p["end"] - 0.005:
            problems.append(f"lines {p['id']} / {q['id']} overlap {p['end'] - q['start']:.3f}s")

    # ---- dialogue bus
    n = int(round(duration * SR))
    bus = np.zeros(n + SR)
    for r in recs:
        s = int(round(r["clip_start"] * SR))
        x = r["audio"]
        if s < 0:
            x, s = x[-s:], 0
        bus[s:s + len(x)] += x[: len(bus) - s]
    st = room_reverb(bus, wet_db=float(mopts.get("dialog_reverb_db", -21)))[:, :n]
    write(os.path.join(BUILD, "narration.wav"), st)
    Ld = lufs(st)

    if not a.no_whisper:
        from measure import wer, whisper
        for r in recs:
            hyp = whisper(r["audio"])
            r["whisper"], r["wer"] = hyp, round(wer(r["text"], hyp), 2)
            if r["wer"] > 0.25:
                problems.append(f"{r['id']}: whisper heard '{hyp}' for '{r['text']}' (WER {r['wer']})")

    # ---- SFX cues
    cues = []
    for c in (load_json(a.cues)["cues"] if os.path.exists(a.cues) else []):
        cues.append({**c, "t": resolve_t(c["t"], grid)})
    cues.sort(key=lambda c: c["t"])

    # ---- timeline
    def shot_at(t):
        for s in shots:
            if s["start"] - 1e-6 <= t < s["end"]:
                return s["id"]
        return shots[-1]["id"]
    for w in (w for r in recs for w in r["words"]):
        w["shot"] = shot_at(w["start"])
    out_shots = []
    for s in shots:
        ls = [r for r in recs if s["start"] - 1e-6 <= r["start"] < s["end"]]
        ws = [w for r in recs for w in r["words"] if w["shot"] == s["id"]]
        sec = "outro" if s["start"] >= grid["outro_start"] - 0.2 else "dialogue"
        out_shots.append({**s, "section": sec,
                          "caption": "word" if sec == "dialogue" else "outro_captions",
                          "speaker": ws[0]["speaker"] if ws else None,
                          "line": " ".join(r["text"] for r in ls),
                          "lines": [r["id"] for r in ls],
                          "words": ws,
                          "sfx": [c for c in cues if s["start"] - 1e-6 <= c["t"] < s["end"]]})
    tl = {"version": 2, "fps": sc.get("fps", 30), "width": sc["size"][0], "height": sc["size"][1],
          "duration": duration,
          "shots": out_shots,
          "lines": [{k: v for k, v in r.items() if k != "audio"} for r in recs],
          "words": sorted([w for r in recs for w in r["words"]], key=lambda w: w["start"]),
          "talking": [{"speaker": r["speaker"], "line": r["id"], "start": r["start"], "end": r["end"]} for r in srt],
          "overlay": sc.get("overlay"),
          "outro_captions": sc.get("outro_captions"),
          "grid": grid,
          "sfx": cues,
          "music": mopts,
          "audio": {"narration": "build/narration.wav", "lines": "build/lines/<id>.wav", "music": "build/music.wav",
                    "sfx": "build/sfx.wav", "mix": "build/mix.wav", "dialogue_lufs": round(Ld, 2)},
          "problems": problems}
    save_json(os.path.join(BUILD, "timeline.json"), tl)
    print(f"[build_audio] {len(recs)} lines, {duration:.3f}s, dialogue bus {Ld:.1f} LUFS -> build/timeline.json, build/narration.wav")
    print(f"  {'id':4s} {'speaker':8s} {'window':>15s} {'achieved':>15s}  mode     speed  stretch  whisper")
    for r in recs:
        f = r["fit"]
        print(f"  {r['id']:4s} {r['speaker']:8s} {r['window'][0]:6.3f}-{r['window'][1]:6.3f}  {r['start']:6.3f}-{r['end']:6.3f}  "
              f"{f['mode']:8s} {f['speed']:.3f}  x{f['stretch']:.3f}  {r.get('whisper', '')}")
    for p in problems:
        print("  PROBLEM:", p)
    if problems and a.strict:
        sys.exit(2)


if __name__ == "__main__":
    main()
