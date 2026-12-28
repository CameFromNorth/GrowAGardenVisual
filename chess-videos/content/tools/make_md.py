import json
p = json.load(open('../plan.json'))
L = ["# Chess Shorts – content plan (verified)", "",
     "All positions/moves validated with python-chess; engine checks with Stockfish 17 (see `tools/analysis.json`, `tools/verify_output.txt`).", "",
     "| # | slug | title | category | claim | plies | key move unique? | aha |", "|---|---|---|---|---|---|---|---|"]
for i, x in enumerate(p, 1):
    v = x['verification']
    L.append(f"| {i} | {x['slug']} | {x['title_tr']} | {x['category']} | {x['claim']} | {len(x['main_line'])} | {'yes' if v['key_move_unique'] else 'no'} ({v['key_move_note']}) | {x['aha']} |")
L += ["", "## Lines", ""]
for x in p:
    ml = x['main_line']; b = x['start_fen'].split()
    L.append(f"**{x['slug']}** – {x['hook_tr']}  \nFEN `{x['start_fen']}`  \nMain: " + " ".join(m['san'] for m in ml) + f"  (think before ply {x['think_moment_ply']}: {ml[x['think_moment_ply']]['san']})  ")
    for s in x['side_lines']:
        L.append(f"- after ply {s['after_ply']}: " + " ".join(m['san'] for m in s['moves']) + f" → {s['verdict']} [{s['eval'].split(' pv')[0]}]")
    L.append("")
open('../plan.md', 'w').write("\n".join(L))
