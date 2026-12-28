# king-hunt-2007

Michal Krasenkow - Hikaru Nakamura, Casino de Barcelona, 19 October 2007, round 2, 0-1: 18...Qb6 to 28...Bc8 as a 43.7 s story in the look of `edits/polgar-2002` / `edits/one-move-title`
(flat board, black-and-white photo pieces, one red). The walk of the white king is painted on the board step by step, and lit again square by square before he resigns.
The black queen and the white king of the first 3D insert, and the black rook and the fallen king of the last one, are symbols.

Song: Let Down (sped up), one uncut stretch, 194.089 to 237.822 s, one constant gain. It is played by hand (beats 0.47-0.51 s apart), so `plan.py` holds a measured table of beats and no
formula. Every ply lands on a bass drum (every second beat; see check.py). 21...Qxf2+ lies on 204.67 s, the strongest blow of the first 27 s (+12 dB in the bass); the strongest of the whole
stretch (226.87 s, +16 dB) carries the mate of the line that was not played; "white resigned." is the last blow of the band (232.76 s).
Ending: from that blow on nobody strikes again and the last chord of the band rings and dies down (-16 to -27 dB rms in 5 s). The film ends in it, before the keyboard that plays the record out alone
comes in at 237.85 s. The very end of the file (246 s) would have meant 13 s of quiet playout.

    plan.py      the film as data: beats, landings, the line that was not played, texts, red squares, camera
    beats.py     how the beats were measured
    shots.py     two 3D inserts without a board; photo.py renders them with Mitsuba
    board.py, draw.py, film.py      flat board (White at the bottom), type, film look
    render.py    --beats 0,23,.. | --draft | --range f0,f1 | full, --workers N
    sound.py     song + piece and air sounds; "finals" writes edits/private and edits/out
    check.py     moves = PGN = lichess, claims (Stockfish), landings against onsets measured in the song, captions; "final" also the finished files
    build.sh     everything in order; needs the sprites of edits/queen-for-king, the light meshes of edits/money-carlsen and edits/photo_set/setup.sh

Moves: `edits/games/krasenkow-nakamura-2007.pgn`, equal to the lichess masters database, https://explorer.lichess.ovh/masters/pgn/QqTuujMn (downloaded). The film starts after 18.bxc4.
Not played, and marked so on screen: 29.h3 Rh6+ 30.Qh5 Rexh5#.

Claims. Apart from lichess the web pages were read only as search summaries; the sites could not be opened from the build machine.
- "barcelona, 2007": the database; https://en.chessbase.com/post/nakamura-wins-magistral-d-escacs-in-barcelona
- "19 years old": search summary (age 19, FIDE 2648; Krasenkow 2668), chess.com, https://www.chess.com/article/view/an-amazing-queen-sacrifice . "grandmaster" for Krasenkow:
  https://en.chessbase.com/post/hikaru-nakamura-my-best-game-ever ("a brilliancy against Polish GM Michal Krasenkow")
- "hikaru gave away his queen. then he hunted the king.": 21...Qxf2+ 22.Kxf2 and the moves after it. "a queen for one pawn.": what these two moves take. With the pieces Black wins back it is a sound
  sacrifice: Stockfish 17 gives -4.5 after 21...Qxf2+.
- "first a pawn, then two knights.": 19...dxc4, 20...Rxc6, 21.Bxf6. "his queen was attacked.": by Rb1 after 21.Bxf6. "he did not save it.": 21...Qxf2+.
- "the king came out.": 23.Kf3 (not forced; 23.Bd4 was better). "one legal move: forward.": 24.Kg4 is the only legal move after 23...Rxf6+.
- "five checks in a row.": 21...Qxf2+ to 25...Rg6+. "a pawn shut the door.": 26...f6 takes g5 from the king. "no check this time. just one quiet move.": 28...Bc8.
- "whatever white plays, it is mate.", "the best defence lasts 6 moves": Stockfish 17: mate in 6 after 28...Bc8, 29.Bd5+ Rxd5 30.g4 Rd3 31.Qf3 Rxf3 32.Nxf3 Rxg4+ 33.Kh3 Rg5+ 34.Kh4 Bf2#.
- "the king had walked six steps.": g1-f2-f3-g4-g5-h5-h4, six moves of the king. "no way home.": the forced mate.
- "white resigned.": the game ends 0-1 after 28...Bc8 in a position that is not mate and with White to move. No page was found that says the word "resigned"; it is read from the score.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
