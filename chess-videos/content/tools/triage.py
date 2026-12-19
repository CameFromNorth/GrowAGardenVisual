import chess, chess.engine, chess.pgn, io, sys
sys.path.insert(0, __file__.rsplit('/',1)[0])
from candidates import C, G
SF="/home/user/GrowAGardenVisual/chess-videos/vendor/sf"
def start_board(c):
    if 'fen' in c: return chess.Board(c['fen'])
    g = chess.pgn.read_game(io.StringIO(G[c['game']])); b = g.board()
    for i, m in enumerate(g.mainline_moves()):
        if i >= c['ply']: break
        b.push(m)
    return b
eng = chess.engine.SimpleEngine.popen_uci(SF); eng.configure({"Threads":2,"Hash":256})
only = sys.argv[1:]
for c in C:
    if only and c['slug'] not in only: continue
    b = start_board(c); print("==", c['slug'], b.fen(), "valid", b.is_valid())
    try:
        mv = [b.parse_san(s) for s in []]
        bb = b.copy(); line=[]
        for s in c['main'].split():
            m = bb.parse_san(s.rstrip('?!')); line.append(bb.san(m)); bb.push(m)
        print("  main ok:", " ".join(line), "| end mate" if bb.is_checkmate() else ("| stalemate" if bb.is_stalemate() else ""))
    except Exception as e:
        print("  MAIN ILLEGAL at", s, e)
    info = eng.analyse(b, chess.engine.Limit(depth=20), multipv=3)
    print("  start:", [(b.san(i['pv'][0]), str(i['score'].pov(b.turn))) for i in info])
eng.quit()
