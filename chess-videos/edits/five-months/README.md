# five-months

Garry Kasparov and the match that was stopped, told in the manner of `edits/queen-for-king` (black-and-white film, very large type, one red, a flat board with
photo pieces seen from Black's side, the last scene in colour). Game: Karpov - Kasparov, Moscow, 9 November 1985, game 24 of the new match, 0-1. 45.5 s, 1365 frames.
Song: Queen St. (sped up), one uncut stretch from 61.854 s to the end of the recording (the last bar ends at 107.27 s, silence from about 107.3 s), one constant gain, 116.41 bpm.

    plan.py      beat grid, landings, the game from the PGN, the line that was not played
    shots.py     three 3D pictures with their own clocks: two kings leaning on each other over a chess clock; the knight steps aside and the white king falls;
                 the same two kings in the evening. The score (five pawns to three) is put together in render.py from cut-outs of edits/photo_set
    photo.py     renders them with Mitsuba (environment of edits/photo_set); in between, frames are optical flow (shots.keys)
    board.py, draw.py, chalk.py, film.py      from edits/queen-for-king; board.py has the four unplayed plies
    render.py    captions, giants, camera events, dives, scenes: --beats 0,4.8,.. | --draft | full, --workers N
    sound.py     song + piece, chalk and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, prices, engine, beats, captions; "final" also the finished files
    build.sh     everything in order

Beats: bass drum on 1, clap on 2 and 4, beat 3 has only a hi-hat and gets no move. Every ply lands on one of the three drums, so moves are one or two beats apart
(0.515 or 1.03 s). 40.e5, the move that lost, is on beat 56, the hit with the steepest rise of the whole stretch (+11.4 dB); after it the film waits three beats.
42...Nd4+ is on a bass drum too (beat 64).

The game starts at 24...Rce8 and shows every move from there to the end. Between 40.e5 and the resignation: check, check, check, the unplayed mate, "white resigned." -
the film ends 4.98 s after that caption starts to come in and 4.75 s after the king hits the floor.
check.py also measures: captions fully still for 1.5 s (2 s for three lines), 60 px margins, no letters touching, both squares of every move in the picture,
at most one caption for two moves, no burnt-out frames, the decisive move on the steepest hit.

The line on the blackboard (43.Kg1 Nf3+ 44.Kh1 Qg1#) is marked "not played"; White resigned after 42...Nd4+.

## Facts
Web pages were read only as search summaries (wikipedia, chessbase, spectator, csmonitor and chess.com cannot be opened from the build machine).
- "they played for five months. then the match was stopped.", "behind, 3 – 5.": 10 September 1984 to February 1985, 48 games, Karpov ahead 5-3, ended without a result:
  https://en.wikipedia.org/wiki/World_Chess_Championship_1984%E2%80%931985 ; https://en.chessbase.com/post/25-years-ago-termination-of-the-first-k-k-match ;
  https://archive.spectator.co.uk/article/23rd-february-1985/8/the-world-chess-championship . (Last game 8 February, announcement 15 February. No reason is given in the film.)
- "kasparov was 21": born 13 April 1963, so 21 from the first to the last day of that match.
- "a new match. the last game. ", moscow 1985: 3 September to 9 November 1985, best of 24, this is game 24:
  https://en.wikipedia.org/wiki/World_Chess_Championship_1985 ; https://en.chessbase.com/post/40-years-ago-kasparov-becomes-world-champion
- "white had to win.": the score was 12-11 for Kasparov and at 12-12 Karpov would have kept the title (same two sources).
- "he was 22 and world champion.": 9 November 1985 minus 13 April 1963 = 22 years; https://en.wikipedia.org/wiki/World_Chess_Championship_1985 ;
  https://archive.spectator.co.uk/article/16th-november-1985/56/chess

## Chess (check.py asserts all of it)
PGN: https://explorer.lichess.ovh/masters/pgn/M8uceTgB . A search summary of The Spectator (10 December 1988) agrees in the parts it quotes (13.Qd2 Bd7 14.Nb3 b6 15.g4 Bc8 16.g5 Nd7
17.Qf2 ... 22.Rh3 Bg7, 42.Kxg2 Nd4+ White resigns); no complete second copy could be opened.
- "he gave a pawn.": 28.Bxb6, nothing taken back until 34...Nxc2. "he gave one more.": 32.fxg5. (26.gxf6 e.p. Nxf6 before that was pawn for pawn.)
- "a rook came for his king.": 27.Rg3, 30.Rg4, 31.Rh4, which then attacks h7.
- "white went for the pawns.": 36.Rxd6, 37.Qxa6. "he took a knight.": 37...Rxb3. (33...Nxe3 34.Qxe3 and 41...Bxg2+ 42.Kxg2, a piece for a piece, have no caption.)
- "one pawn move lost the game.": 40.e5; Stockfish depth 24: -0.1 before it, -6.1 after it. (36.Rxd6 had been a mistake too, 37...Rxb3 gave the chance back.)
- "he gave check after check.": 40...Qa7+, 41...Bxg2+, 42...Nd4+.
- "a knight stepped aside.": 42...Nd4+ opens the second rank; the only piece giving check is the rook on b2, the king's square turns red.
- "if the king hides on g1: mate.": 43.Kg1 Nf3+ 44.Kh1 Qg1#. Every other reply loses too (at least -6.8).

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
