"""Merge candidates + analysis.json + texts into ../plan.json and ../plan.md"""
import json, sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from candidates import C
from texts import T, ORDER
A = json.load(open('analysis.json'))
cand = {c['slug']: c for c in C}

def val(e):
    if e.startswith('#'):
        n = int(e[1:]); return 10000 - abs(n) if n > 0 else -10000 + abs(n)
    return float(e) * 100

def unique_note(pm, claim):
    tops = pm['top']; best = tops[0]; sec = tops[1] if len(tops) > 1 else None
    played = pm['san']
    if sec is None: return True, "only legal move"
    b, s = val(best[1]), val(sec[1])
    if b >= 9000 and s < 9000 and s < 500: return True, f"only mating move; 2nd best {sec[0]} {sec[1]}"
    if b >= 9000 and s >= 500: return False, f"2nd best {sec[0]} {sec[1]} is also decisive"
    if 'draw' in claim: uniq = s < -150
    elif claim.startswith('mate'): uniq = s < 9000
    elif b < 150: return False, f"trap position: 2nd best {sec[0]} {sec[1]} keeps a similar eval; the move only sets the trap"
    else: uniq = s < 150 or (b - s > 400 and s < 300)
    return uniq, f"2nd best {sec[0]} {sec[1]}"

plan = []
for slug in ORDER:
    c, a, t = cand[slug], A[slug], T[slug]
    ml = a['main_line']; assert len(t['comments']) == len(ml), slug
    main = [{"uci": m['uci'], "san": m['san'], "comment": t['comments'][i]} for i, m in enumerate(ml)]
    sides = []
    for i, s in enumerate(a['side_lines']):
        sides.append({"after_ply": s['after_ply'], "label": s['label'], "moves": s['moves'],
                      "verdict": t['sides'][i], "eval": s['eval']})
    per = []
    for pm in a['per_move']:
        if pm['side'] == 'narrator':
            u, note = unique_note(pm, c['claim'])
            rank = "best" if pm['rank'] == 0 else (f"engine rank {pm['rank']+1} (equal-result alternative)" if pm['rank'] is not None else f"not in top3, eval {pm.get('played_eval')}")
            per.append(f"ply {pm['ply']} {pm['san']} [{pm['top'][0][1]}] {rank}; {note}; {'unique' if u else 'not unique'}")
        else:
            if pm['rank'] == 0: per.append(f"ply {pm['ply']} {pm['san']} (opp): engine's top defence")
            else: per.append(f"ply {pm['ply']} {pm['san']} (opp): engine prefers {pm['top'][0][0]} {pm['top'][0][1]}; played {pm.get('played_eval') or pm['top'][pm['rank']][1]}")
    k = c['think']
    kp = a['per_move'][k]; assert kp['side'] == 'narrator', slug
    ku, knote = unique_note(kp, c['claim'])
    plan.append({
        "slug": slug, "category": c['category'], "title_tr": t['title_tr'], "hook_tr": t['hook_tr'],
        "source": t['source'], "orientation": c['orientation'], "start_fen": a['start_fen'],
        "side_to_move": a['start_fen'].split()[1], "claim": c['claim'], "main_line": main, "side_lines": sides,
        "think_moment_ply": k, "aha": t['aha'],
        "verification": {"engine": "Stockfish 17", "depth": a['start_depth'], "start_eval": a['start_eval'] + " (narrator's view)",
            "start_top3": a['start_top'],
            "key_move_unique": ku, "key_move_note": f"{kp['san']}: {kp['top'][0][1]}; {knote}",
            "end_of_main_line": a['end'], "per_move": per}})
json.dump(plan, open('../plan.json', 'w'), indent=1, ensure_ascii=False)
print(len(plan), "items written")
