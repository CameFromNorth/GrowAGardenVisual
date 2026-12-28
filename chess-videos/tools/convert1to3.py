#!/usr/bin/env python3
"""First-draft converter: Stil 1 script (scripts/<id>.json) -> Stil 3 script (scripts3/<id>.json).

  .venv/bin/python tools/convert1to3.py scripts/17-sibirya-tuzagi.json [--out scripts3/x.json] [--force] [--engine]

What it does (a human/agent then polishes the draft):
* UPPERCASE captions -> Turkish sentence case (I->ı, İ->i; notation tokens like Ad4!!, h3, Vxe8# kept).
* opening hook: if an early beat jumps back to the initial position ("baştan başlayalım"), the beats before it
  become the `hook` (shown first on the later position) and the jump becomes the automatic rewind.
* arrows -> `line` (red=threat, green/blue=defend, yellow/orange=target); highlights -> `glow`.
  Lines that python-chess says are not a real attack/defence are downgraded to `target` (or dropped).
* "Ne yaparsın?" beat + countdown beat -> one beat with a question `card` (tag "Sıra sende") + timer dial.
* `tag` from badges/keywords (KİLİT HAMLE, HATA, MAT, ŞAH, ÇATAL, AÇMAZ, FEDA, TUZAK, AÇILIŞ ...);
  `highlight` = the punchline words of mate / brilliant beats.
* set_position back to a position seen before -> `"style": "rewind"`.
* `expression` and `caption_pop` are dropped; `say` is kept verbatim (so the cached TTS timing is reused).
Finally it runs the Stil 3 validator and prints what is left to fix (unverified claims etc.).
"""
import argparse
import copy
import json
import re
import sys
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine3 import script as S3  # noqa: E402
from engine3.validate import validate  # noqa: E402

INITIAL = chess.STARTING_FEN
TOKEN = re.compile(r"^[\"'(]*([KQRBNŞVFAkqrbn]?[a-h]?[1-8]?x?[a-h][1-8](=[A-ZŞVKFA])?[+#]?[!?]*|O-O(-O)?[+#]?[!?]*|"
                   r"[a-h][1-8]'?\w*|[a-h]x[a-h][1-8]\w*)[\"'),.:;!?]*$")
KEYWORD_TAGS = [("MAT", r"\bMAT\b"), ("PAT", r"\bPAT\b"), ("ÇATAL", r"ÇATAL"), ("AÇMAZ", r"AÇMAZ"),
                ("FEDA", r"FEDA"), ("TUZAK", r"TUZAK"), ("TERFİ", r"TERFİ|VEZİR ÇIK"), ("ZUGZWANG", r"ZUGZWANG"),
                ("OPOZİSYON", r"OPOZİSYON"), ("TEHDİT", r"TEHDİT"), ("ŞAH", r"ŞAH!|ŞAH\.|ŞAH ÇEK")]
BADGE_TAGS = {"brilliant": "KİLİT HAMLE", "great": "GÜÇLÜ HAMLE", "blunder": "HATA", "mistake": "HATA",
              "mate": "MAT"}


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def tr_upper_first(s: str) -> str:
    if not s:
        return s
    c = s[0]
    return ({"i": "İ", "ı": "I"}.get(c, c.upper())) + s[1:]


def sentence_case(cap: str, say: str = "") -> str:
    """UPPERCASE caption -> sentence case; notation tokens kept; proper casing borrowed from `say` when the
    same word occurs there (e.g. names)."""
    words = [w for w in cap.split() if not TOKEN.match(w)]
    letters = "".join(c for w in words for c in w if c.isalpha())
    if not letters or letters != letters.upper():
        return cap                      # already mixed case
    known = {}
    for w in re.findall(r"[\w'’-]+", say):
        if w[:1].isupper() and w[1:] == w[1:].lower():
            known[tr_lower(w)] = w
    out, new_sentence = [], True
    for word in re.split(r"(\s+)", cap):
        if not word.strip():
            out.append(word)
            continue
        if TOKEN.match(word):
            w = word
        else:
            w = tr_lower(word)
            core = re.sub(r"[^\w'’-]", "", w)
            if core in known and not new_sentence:
                w = w.replace(core, known[core])
            if new_sentence:
                w = tr_upper_first(w)
        out.append(w)
        new_sentence = word[-1] in ".!?"
    return "".join(out)


def convert(s1: dict) -> tuple[dict, list[str]]:
    notes = []
    beats = copy.deepcopy(s1["beats"])
    s3 = {k: s1[k] for k in ("id", "title", "description", "hashtags", "orientation", "voice") if k in s1}
    s3["header"] = s1.get("title", "").split(":")[0].strip()
    s3["start_fen"] = s1["start_fen"]
    s3["notes"] = (s1.get("notes", "") + " | converted from Stil 1 by tools/convert1to3.py (draft)").strip(" |")
    # ---- hook: an early set_position back to the initial position
    for k, b in enumerate(beats[:3]):
        sp = [a for a in b.get("actions", []) if a["type"] == "set_position"]
        if k >= 1 and sp and chess.Board(sp[0]["fen"]).board_fen() == chess.Board(INITIAL).board_fen():
            s3["hook"] = {"fen": s1["start_fen"], "title": s3["header"], "beats": beats[:k]}
            s3["start_fen"] = sp[0]["fen"]
            b["actions"] = [a for a in b["actions"] if a is not sp[0]]
            beats = beats[k:]
            notes.append(f"hook = first {k} beat(s); main story starts at the initial position with a rewind")
            break
    # ---- question + countdown -> card
    merged = []
    for b in beats:
        acts = b.get("actions", [])
        cd = [a for a in acts if a["type"] == "countdown"]
        if cd and not b.get("caption") and merged:
            q = merged[-1]
            q.setdefault("actions", []).append({"type": "card", "text": sentence_case(q.get("caption", ""), q.get("say", "")),
                                                "tag": "Sıra sende", "at": 0.0})
            q["actions"].append({"type": "countdown", "seconds": cd[0].get("seconds", 3)})
            q["caption"] = ""
            notes.append("question beat + countdown merged into a card with the timer dial")
            continue
        merged.append(b)
    beats = merged
    seen = {chess.Board(s3.get("hook", {}).get("fen", s1["start_fen"])).board_fen()}
    out_beats = []
    for b in beats:
        nb = {}
        raw_cap = b.get("caption", "")
        nb["caption"] = sentence_case(raw_cap, b.get("say", ""))
        nb["say"] = b.get("say", "")
        acts = []
        tag = ""
        for a in b.get("actions", []):
            t = a["type"]
            if t == "arrow":
                acts.append({"type": "line", "from": a["from"], "to": a["to"],
                             "color": S3.ARROW_MAP[a.get("color", "red")], **({"at": a["at"]} if "at" in a else {})})
            elif t == "highlight":
                acts.append({"type": "glow", "squares": a["squares"], "color": S3.HL_MAP[a.get("color", "yellow")],
                             **({"at": a["at"]} if "at" in a else {})})
            elif t == "set_position":
                na = {k: v for k, v in a.items() if k != "fade"}
                bf = chess.Board(a["fen"]).board_fen()
                na["style"] = "rewind" if bf in seen else ("fade" if a.get("fade") else "cut")
                seen.add(bf)
                acts.append(na)
            else:
                acts.append(dict(a))
            if t == "move" and a.get("badge") in BADGE_TAGS and not tag:
                tag = BADGE_TAGS[a["badge"]]
                if a["badge"] in ("brilliant", "mate"):
                    words = nb["caption"].split()
                    if len(words) >= 2:
                        nb["highlight"] = [" ".join(words[-2:])]
        for name, rx in KEYWORD_TAGS:
            if not tag and re.search(rx, raw_cap):
                tag = name
        n_moves = sum(1 for a in acts if a["type"] == "move")
        if not tag and n_moves >= 3:
            tag = "AÇILIŞ" if any(a.get("san", "") in ("e4", "d4", "c4", "Nf3") for a in acts) else "VARYANT"
        if tag:
            nb["tag"] = tag
        for k in ("hold", "min_duration"):
            if k in b:
                nb[k] = b[k]
        if acts:
            nb["actions"] = acts
        out_beats.append(nb)
    if "hook" in s3:
        hb = []
        for b in s3["hook"]["beats"]:
            nb = {"caption": sentence_case(b.get("caption", ""), b.get("say", "")), "say": b.get("say", "")}
            acts = []
            for a in b.get("actions", []):
                if a["type"] == "arrow":
                    acts.append({"type": "line", "from": a["from"], "to": a["to"], "color": S3.ARROW_MAP[a.get("color", "red")],
                                 **({"at": a["at"]} if "at" in a else {})})
                elif a["type"] == "highlight":
                    acts.append({"type": "glow", "squares": a["squares"], "color": S3.HL_MAP[a.get("color", "yellow")],
                                 **({"at": a["at"]} if "at" in a else {})})
                elif a["type"] != "set_position":
                    acts.append(dict(a))
            if acts:
                nb["actions"] = acts
            hb.append(nb)
        s3["hook"]["beats"] = hb
    s3["beats"] = out_beats
    return s3, notes


def fix_lines(s3: dict, notes: list) -> None:
    """Downgrade threat/defend lines that are not literally true (python-chess) to target, drop impossible ones."""
    from engine3.validate import _line_truth
    for _ in range(5):
        tl = S3.build_timeline(s3, None, None, strict=False)
        bad = [(o, _line_truth(o)) for o in tl.overlays if o.kind == "line"]
        bad = [(o, m) for o, m in bad if m]
        if not bad:
            return
        for o, msg in bad:
            where = o.data["where"]                      # "beat i action j" / "hook beat i action j"
            m = re.match(r"(hook )?beat (\d+) action (-?\d+)", where)
            hook, i, j = bool(m.group(1)), int(m.group(2)), int(m.group(3))
            beat = (s3["hook"]["beats"] if hook else s3["beats"])[i]
            a = beat["actions"][j]
            if a.get("color") in ("threat", "defend"):
                a["color"] = "target"
                notes.append(f"{where}: {a['from']}->{a['to']} is not a real attack/defence -> target")
            else:
                a["_drop"] = True
                notes.append(f"{where}: {a['from']}->{a['to']} dropped ({msg.split(': ')[-1]})")
        for bl in ([s3["hook"]["beats"]] if "hook" in s3 else []) + [s3["beats"]]:
            for b in bl:
                if "actions" in b:
                    b["actions"] = [a for a in b["actions"] if not a.get("_drop")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--out")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--engine", action="store_true", help="also run the Stockfish claim checks")
    a = ap.parse_args()
    s1 = json.loads(Path(a.script).read_text(encoding="utf-8"))
    s3, notes = convert(s1)
    fix_lines(s3, notes)
    out = Path(a.out) if a.out else ROOT / "scripts3" / f"{s3['id']}.json"
    if out.exists() and not a.force:
        print(f"{out} exists (use --force or --out)", file=sys.stderr)
        sys.exit(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    for n in notes:
        print("  note:", n)
    tl = S3.build_timeline(s3, None, None, strict=False)
    errors, warnings = validate(tl, use_engine=a.engine)
    for w in warnings:
        print("  WARN ", w)
    for e in errors:
        print("  TODO ", e)
    print(f"  draft: {len(tl.beats)} beats, ~{tl.duration:.0f}s (estimated without TTS), {len(errors)} item(s) to fix")


if __name__ == "__main__":
    main()
