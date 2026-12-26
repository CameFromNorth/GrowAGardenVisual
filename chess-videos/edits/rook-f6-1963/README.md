# rook-f6-1963

Robert James Fischer - Pal Benko, US Championship 1963/64, New York, round 10, 30 December 1963, 1-0: 19.Rf6 to 21.Ne2 as a 28.8 s story in the look of `edits/king-hunt-2007` (second cut).
The film starts with the rook in the air; it lands on f6 0.13 s later. Three lines on the smaller board, marked "not played", answer the "why?":
19.e5 f5 (without the rook the f-pawn closes the bishop's line to h7), 19...Bxf6 20.e5 h6 21.Qxh6+ Kg8 22.Qh7# (the rook is taken), 21...Nb5 22.Qf5 Bxf6 23.Qh7# (why Black gave up).
Every ply of the game from 19.Rf6 to the end is shown, in order; 19.Rf6 is shown a second time at 7.6 s, after the first line. The 36 plies before it are not shown.

Song: The Perfect Girl, one uncut stretch, 145.030 to 173.830 s, one constant gain, machine-played at 129.00 bpm (beats.py): a bass drum on every beat, the snare on the even ones, bars from beats 7, 11, .. 71.
Ending: on beat 71 (173.07 s), the first beat of a new bar, the band stops dead (-11 to -23 dB rms within 0.1 s) and rings out for 0.9 s; at 173.98 s a keyboard comes in alone. The film ends before it in
the quietest 40 ms (-28 dB). The end of the file (188 s) would have meant 14 s without a drum, so nothing for the moves to land on.

    plan.py      the film as data: beats, pieces of the story (game / not played), texts, red squares, camera
    beats.py     how the beats were measured
    board.py, draw.py, film.py      flat board, type, film look (from king-hunt-2007; board.py now takes the story in pieces)
    render.py    --beats 11,23,.. | --draft | --range f0,f1 | full, --workers N
    sound.py     song + piece sounds; "finals" writes edits/private and edits/out
    check.py     moves, claims (Stockfish 17), landings against drums measured in the song, captions; "final" also the finished files

    ln -sfn ../queen-for-king/sprites build/edits/rook-f6-1963/sprites
    .venv/bin/python edits/rook-f6-1963/check.py
    .venv/bin/python edits/rook-f6-1963/render.py --workers 1
    .venv/bin/python edits/rook-f6-1963/sound.py finals
    .venv/bin/python edits/rook-f6-1963/check.py final

Moves: `edits/games/fischer-benko-1963.pgn`. The game is not in the lichess masters database and no database file could be downloaded. The score was written from memory, is legal, and all 41 plies agree with
the score in the web search summaries of the pages below (https://lichess.org/video/9lkZT-lxQxY, https://www.chess.com/blog/sollevy10/a-brilliant-attack and others): seen as summaries only.

Claims. Web pages were read only as search summaries; the sites could not be opened from the build machine.
- "new york 1963": round 10, date 1963.12.30: https://lichess.org/video/9lkZT-lxQxY ; tournament 15 December 1963 to 2 January 1964: https://www.chessgames.com/perl/chess.pl?tid=79231
- "bobby fischer, 20": born 9 March 1943 (search summary, Wikipedia); 20 on every day of the tournament.
- "he put his rook where it could be taken.": 19...Bxf6 is legal; it is the only capture (one black piece can take, not two).
- "without that move: a line to h7. / one pawn closes it.", "the game is level": 19.e5 f5, Stockfish about 0.0. The same reason in The Spectator (Raymond Keene): https://www.spectator.co.uk/?p=60910
- "19.Rf6!!": Stockfish +5.4, every other move about 0.0. The two marks are ours, from the engine.
- "now that pawn can't move.": the f7 pawn has no legal move after 19.Rf6.
- "nothing stops the mate any more": after 19...Bxf6 20.e5 all 31 answers end in mate, in 3 at the latest.
- "the same line opens again.": 20.e5 threatens Qxh7 mate. "no check. no capture. just one quiet move.": 21.Ne2. It carries no mark here (the literature gives 21.Ne2!): Stockfish likes 21.Ne4 as much.
- "save the knight, lose the king.": after 21.Ne2 the knight on d6 is attacked twice and not defended; 21...Nb5, Nc4, Nc8 all allow 22.Qf5 (Nf5 22.Qxf5) and mate on h7. 21...Ne4 only gives the knight away.
  "leave it there, and white wins it": Stockfish +5.3 and more after every other move (21...c5 22.Rxd6).
- "black resigned.": Benko gave up after White's 21st move: https://books.chessbase.com/de/modern-classics/fischer-benko-1963 and The Spectator, above.
Not used on screen: Fischer won the championship 11-0 (same tournament page, Wikipedia).

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
