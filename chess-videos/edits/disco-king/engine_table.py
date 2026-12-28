import chess,chess.pgn,chess.engine
g=chess.pgn.read_game(open('edits/games/hamppe-meitner-1872.pgn'))
e=chess.engine.SimpleEngine.popen_uci('vendor/sf' if __import__('os').path.isfile('vendor/sf') else __import__('glob').glob('vendor/sf/**/stockfish*',recursive=True)[0])
e.configure({'Threads':1,'Hash':512})
b=g.board();i=0
for m in g.mainline_moves():
    san=b.san(m);mv=b.turn;b.push(m);
    d=26 if i>=5 else 16
    inf=e.analyse(b,chess.engine.Limit(depth=d))
    print(i,san,'CHECK' if b.is_check() else '',inf['score'].white(),inf['depth'],[x.uci() for x in inf['pv'][:4]],'legal',b.legal_moves.count(),flush=True);i+=1
    if san=='Bb7+' :
        c=b.copy();c.push(chess.Move.from_uci('c6b7'));inf=e.analyse(c,chess.engine.Limit(depth=30));print('  if Kxb7',inf['score'].white(),inf['depth'],c.variation_san(inf['pv']),flush=True)
print(b.fen())
e.quit()
