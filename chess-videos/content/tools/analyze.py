"""Deep verification of every candidate. Writes analysis.json (per-item engine data)."""
import chess, chess.engine, chess.pgn, io, sys, json, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from candidates import C, G
SF = "/home/user/GrowAGardenVisual/chess-videos/vendor/sf"
DEPTH = 24

def start_board(c):
    if 'fen' in c: return chess.Board(c['fen'])
    g = chess.pgn.read_game(io.StringIO(G[c['game']])); b = g.board()
    for i, m in enumerate(g.mainline_moves()):
        if i >= c['ply']: break
        b.push(m)
    return b

def sc(s):
    if s.is_mate(): return f"#{s.mate()}"
    return f"{s.score()/100:+.2f}"

def parse_line(b, sans):
    out = []; bb = b.copy()
    for s in sans.split():
        m = bb.parse_san(s.rstrip('?!')); out.append({"uci": m.uci(), "san": bb.san(m)}); bb.push(m)
    return out, bb

def terminal(b):
    if b.is_checkmate(): return "checkmate"
    if b.is_stalemate(): return "stalemate"
    if b.is_insufficient_material(): return "insufficient material"
    return None

def main(only):
    eng = chess.engine.SimpleEngine.popen_uci(SF); eng.configure({"Threads": 2, "Hash": 256})
    try: res = json.load(open('analysis.json'))
    except Exception: res = {}
    for c in C:
        if only and c['slug'] not in only: continue
        t0 = time.time()
        b = start_board(c); assert b.is_valid(), c['slug']
        me = chess.WHITE if c['orientation'] == 'white' else chess.BLACK
        assert b.turn == me, ("narrator must move first", c['slug'])
        line, endb = parse_line(b, c['main'])
        info = eng.analyse(b, chess.engine.Limit(depth=DEPTH, time=60), multipv=3)
        out = {"start_fen": b.fen(), "main_line": line,
               "start_eval": sc(info[0]['score'].pov(me)), "start_depth": info[0].get('depth'),
               "start_top": [(b.san(i['pv'][0]), sc(i['score'].pov(me))) for i in info], "per_move": []}
        bb = b.copy()
        for k, mv in enumerate(line):
            m = chess.Move.from_uci(mv['uci'])
            if bb.turn == me:
                inf = eng.analyse(bb, chess.engine.Limit(depth=DEPTH, time=45), multipv=3)
                tops = [(bb.san(i['pv'][0]), sc(i['score'].pov(me))) for i in inf]
                rank = next((j for j, i in enumerate(inf) if i['pv'][0] == m), None)
                pm = {"ply": k, "side": "narrator", "san": mv['san'], "rank": rank, "top": tops, "depth": inf[0].get('depth')}
                if rank is None:
                    bb2 = bb.copy(); bb2.push(m)
                    i2 = eng.analyse(bb2, chess.engine.Limit(depth=DEPTH-2, time=30))
                    pm["played_eval"] = sc(i2['score'].pov(me))
            else:
                inf = eng.analyse(bb, chess.engine.Limit(depth=20, time=20), multipv=2)
                tops = [(bb.san(i['pv'][0]), sc(i['score'].pov(me))) for i in inf]
                rank = next((j for j, i in enumerate(inf) if i['pv'][0] == m), None)
                pm = {"ply": k, "side": "opponent", "san": mv['san'], "rank": rank, "top": tops}
                if rank is None:
                    bb2 = bb.copy(); bb2.push(m)
                    i2 = eng.analyse(bb2, chess.engine.Limit(depth=20, time=20))
                    pm["played_eval"] = sc(i2['score'].pov(me))
            out["per_move"].append(pm); bb.push(m)
        t = terminal(bb)
        if t: out["end"] = t
        else:
            i = eng.analyse(bb, chess.engine.Limit(depth=DEPTH, time=45)); out["end"] = sc(i['score'].pov(me)) + f" (d{i.get('depth')})"
        sides = []
        for (after, label, sans) in c.get('sides', []):
            sb = b.copy()
            for mv in line[:after]: sb.push(chess.Move.from_uci(mv['uci']))
            try:
                sl, se = parse_line(sb, sans)
            except Exception as e:
                sides.append({"after_ply": after, "label": label, "error": str(e)}); continue
            t = terminal(se)
            if t: ev = t
            else:
                i = eng.analyse(se, chess.engine.Limit(depth=22, time=40)); ev = sc(i['score'].pov(me)) + f" (d{i.get('depth')}) pv " + se.variation_san(i['pv'][:6])
            sides.append({"after_ply": after, "label": label, "moves": sl, "eval": ev})
        out["side_lines"] = sides
        out["secs"] = round(time.time() - t0)
        res[c['slug']] = out
        json.dump(res, open('analysis.json', 'w'), indent=1)
        print("done", c['slug'], out["start_eval"], out["end"], out["secs"], "s", flush=True)
    eng.quit()

if __name__ == '__main__':
    main(sys.argv[1:])
