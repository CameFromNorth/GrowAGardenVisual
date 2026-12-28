"""Independent re-check of content/plan.json: legality of every FEN/move, SAN regeneration,
side-line legality, plus an engine spot check (start eval sign/size and key move)."""
import json, sys, chess, chess.engine
PLAN = "/home/user/GrowAGardenVisual/chess-videos/content/plan.json"
SF = "/home/user/GrowAGardenVisual/chess-videos/vendor/sf"
DEPTH = int(sys.argv[1]) if len(sys.argv) > 1 else 22
plan = json.load(open(PLAN))
eng = chess.engine.SimpleEngine.popen_uci(SF); eng.configure({"Threads": 2, "Hash": 256})

def check(item):
    errs = []
    b = chess.Board(item['start_fen'])
    if not b.is_valid(): return [f"invalid FEN {b.status()}"]
    if ("w" if b.turn else "b") != item['side_to_move']: errs.append("side_to_move mismatch")
    me = b.turn
    if item['orientation'] != ("white" if me else "black"): errs.append("orientation != side to move")
    boards = [b.copy()]
    for k, mv in enumerate(item['main_line']):
        m = chess.Move.from_uci(mv['uci'])
        if m not in b.legal_moves: errs.append(f"illegal main ply {k} {mv['uci']}"); return errs
        if b.san(m) != mv['san']: errs.append(f"SAN mismatch ply {k}: {b.san(m)} vs {mv['san']}")
        b.push(m); boards.append(b.copy())
    for sl in item['side_lines']:
        sb = boards[sl['after_ply']].copy()
        for mv in sl['moves']:
            m = chess.Move.from_uci(mv['uci'])
            if m not in sb.legal_moves: errs.append(f"illegal side move {mv['uci']} ({sl['label']})"); break
            if sb.san(m) != mv['san']: errs.append(f"side SAN mismatch {mv['san']}")
            sb.push(m)
    if item['main_line'][-1]['san'].endswith('#') and not b.is_checkmate(): errs.append("final # but not mate")
    k = item['think_moment_ply']
    kb = boards[k]
    if kb.turn != me: errs.append("think moment is not narrator's move")
    # engine spot checks
    st = eng.analyse(boards[0], chess.engine.Limit(depth=DEPTH))
    sc = st['score'].pov(me)
    claim = item['claim'].lower()
    v = sc.score(mate_score=100000)
    if 'draw' in claim and abs(v) > 60: errs.append(f"draw claim but start eval {sc}")
    if 'draw' not in claim and 'trap' not in claim and v < 150: errs.append(f"win claim but start eval {sc}")
    if 'trap' in claim and v < -100: errs.append(f"trap start eval too bad {sc}")
    if claim.startswith('mate') and not sc.is_mate(): errs.append(f"mate claim but no mate score {sc}")
    ki = eng.analyse(kb, chess.engine.Limit(depth=DEPTH), multipv=3)
    key = chess.Move.from_uci(item['main_line'][k]['uci'])
    kbest = ki[0]['score'].pov(me).score(mate_score=100000)
    kp = next((i for i in ki if i['pv'][0] == key), None)
    if kp is None: errs.append(f"key move {item['main_line'][k]['san']} not in engine top 3")
    elif (kbest - kp['score'].pov(me).score(mate_score=100000) > 30 and not ki[0]['score'].is_mate()
          and kp['score'].pov(me).score(mate_score=100000) < 500):  # both decisive (>+5) = claim preserved
        errs.append(f"key move clearly worse than engine best {kb.san(ki[0]['pv'][0])}")
    return errs, str(sc), kb.san(ki[0]['pv'][0])

fails = 0
for it in plan:
    r = check(it)
    if isinstance(r, list): errs, sc, best = r, "-", "-"
    else: errs, sc, best = r
    fails += bool(errs)
    print(f"{'PASS' if not errs else 'FAIL'}  {it['slug']:22} start={sc:>8} key={it['main_line'][it['think_moment_ply']]['san']:8} engine_best={best:8} {'; '.join(errs)}", flush=True)
eng.quit()
print(f"\n{len(plan)-fails}/{len(plan)} PASS")
sys.exit(1 if fails else 0)
