# double-blunder-2014

Magnus Carlsen - Viswanathan Anand, World Championship 2014, game 6, Sochi, 15 November 2014, 1-0 (38 moves): 24.Bd1 to 27.Ke2 and 32.Be4+ to 38.Re7+ as a 43.2 s story in the look of
`edits/polgar-2002` (flat board, black-and-white photo pieces, one red). Carlsen blunders with 26.Kd2, Anand misses 26...Nxe5 one move later.

Song: All the Stars, one uncut stretch, 186.632 to 229.799 s, one constant gain. A bass drum lies on every beat (about 0.621 s, measured table in `plan.py`), every ply lands on one (check.py).
26.Kd2 lies on 199.061 s: the bass is gone for 0.6 s and comes back there (about +45 dB below 70 Hz).
Ending: the real end of the song. The last 16-beat phrase starts at 218.89 s, the band stops together on the bar line at 228.82 s, and after it the file holds only the dying echo.
The film ends one second into this echo.

    plan.py      the film as data: beats, landings, the line that was not played, texts, red squares, camera
    beats.py     how the beats were measured
    shots.py     two 3D inserts without a board; photo.py renders them with Mitsuba
    board.py, draw.py, film.py      flat board (White at the bottom), type, film look
    render.py    --beats 0,20,.. | --draft | --range f0,f1 | full, --workers N
    sound.py     song + piece and air sounds; "finals" writes edits/private and edits/out
    check.py     moves = PGN = lichess, claims (Stockfish), landings against onsets measured in the song, captions; "final" also the finished files
    build.sh     everything in order; needs the sprites of edits/queen-for-king, the light meshes of edits/money-carlsen and edits/photo_set/setup.sh

Moves: `edits/games/carlsen-anand-2014-g6.pgn`, downloaded from the lichess masters database (https://explorer.lichess.ovh/masters/pgn/Gf1tgtQw).
The plies 27...a3 to 31...Ba4 are left out; the words say "five moves later". Not played, and marked so on screen: 26...Nxe5 27.Rxg8 Nxc4+ 28.Kd3 Nb2+ 29.Kd2 Rxg8.

Claims. Apart from lichess the web pages were read only as search summaries; the sites could not be opened from the build machine.
- "game 6 of 12", "2.5 - 2.5", "sochi, 2014": https://theweekinchess.com/chessnews/events/world-chess-championship-2014/massively-relieved-carlsen-takes-the-lead-in-dramatic-world-championship-game-6 ;
  https://en.wikipedia.org/wiki/World_Chess_Championship_2014 (12 games; 3.5-2.5 after this one)
- "carlsen took a minute": 63 seconds for 26.Kd2, and 60 seconds later came 26...a4:
  https://www.chess.com/news/view/magnus-carlsen-wins-dramatic-game-6-in-sochi-world-championship-5001
- "carlsen had seen it. anand had not." / "anand saw it, too. one move too late.": both saw the tactic as soon as their own move was played: the same chess.com report;
  Hindustan Times, https://www.pressreader.com/india/hindustan-times-lucknow/20141116/282454232288110 . Both rest on what the players said afterwards.
- "black could take this pawn", "a check comes first", "two pawns up": python-chess (pawns 6 to 4 at the end of the line); the same idea in
  https://en.chessbase.com/post/sochi-g6-carlsen-won-anand-missed-big-chance . With 30.Rxh6 White could win one pawn back; Stockfish then still gives about -2.3.
- "engine: +0.2 -> -2.2 -> +0.4": Stockfish 17, for White, before 26.Kd2, after it, after 26...a4. Depth 30: +0.18, -2.21, +0.43; depth 32: +0.19, -2.15, +0.40.
  From depth 22 to 32 the numbers wander between +0.1 and +0.3, -2.0 and -2.3, +0.3 and +0.5.
- "about equal": +0.2 to +0.3 in the positions shown before 26.Kd2.
- "the chance was gone": after 27.Ke2 the knight no longer reaches c4 with check; 27...Nxe5 would now lose (about +2.9).
- "the knight he never used was taken": the knight of g6 is the one that could have taken on e5; 33.Bxg6. "even the one he pushed": the pawn of 26...a4 falls on a3, 36.Bxa3.
- "twelve moves after his one chance: anand resigned.": after 38.Re7+ (end of the score, 1-0; chess.com: 38 moves).
- "carlsen kept his title", "6.5 - 4.5": https://en.chessbase.com/post/sochi-g11-in-dramatic-finale-carlsen-retains-title ;
  https://www.chess.com/news/carlsen-wins-defends-title-in-11th-game-5159

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
