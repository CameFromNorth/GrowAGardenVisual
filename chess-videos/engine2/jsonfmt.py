"""Compact, diff-friendly JSON for shot scripts: one cue / camera key per line."""
import json


def dumps(sc: dict) -> str:
    one = lambda x: json.dumps(x, ensure_ascii=False)  # noqa: E731
    out = ["{"]
    keys = [k for k in sc if k != "shots"]
    for k in keys:
        out.append(f" {one(k)}: {one(sc[k])},")
    out.append(' "shots": [')
    for i, sh in enumerate(sc.get("shots", [])):
        head = {k: v for k, v in sh.items() if k not in ("cam", "cues")}
        lines = ["  {" + one(head)[1:-1] + ","]
        cam = sh.get("cam", {})
        if "keys" in cam:
            rest = {k: v for k, v in cam.items() if k != "keys"}
            ks = ",\n                    ".join(one(k) for k in cam["keys"])
            extra = (", " + one(rest)[1:-1]) if rest else ""
            lines.append(f'   "cam": {{"keys": [{ks}]{extra}}},')
        else:
            lines.append(f'   "cam": {one(cam)},')
        cues = sh.get("cues", [])
        lines.append('   "cues": [' + ("" if cues else "]"))
        for j, c in enumerate(cues):
            lines.append("    " + one(c) + ("," if j < len(cues) - 1 else ""))
        if cues:
            lines.append("   ]")
        lines.append("  }" + ("," if i < len(sc["shots"]) - 1 else ""))
        out += lines
    out.append(" ]")
    out.append("}")
    return "\n".join(out) + "\n"
