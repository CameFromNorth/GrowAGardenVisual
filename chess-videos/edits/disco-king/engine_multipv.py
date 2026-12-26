import chess,chess.pgn,chess.engine
g=chess.pgn.read_game(open('edits/games/hamppe-meitner-1872.pgn'))
e=chess.engine.SimpleEngine.popen_uci('vendor/sf');e.configure({'Threads':1,'Hash':512})
b=g.board()
for i,m in enumerate(g.mainline_moves()):
    if i in(6,8,16,18,20,22,24,26,28,30,32,34):
        inf=e.analyse(b,chess.engine.Limit(depth=26),multipv=3)
        print(i,b.san(m),[(b.san(x['pv'][0]),str(x['score'].white()),x['depth']) for x in inf],flush=True)
    if i==17: print('b4 Qxa4', [(b.san(x['pv'][0]),str(x['score'].white())) for x in e.analyse(b,chess.engine.Limit(depth=26),multipv=3)])
    b.push(m)
e.quit()
