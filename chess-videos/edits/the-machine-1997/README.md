# the-machine-1997

Deep Blue - Garry Kasparov, rematch 1997, game 6 (New York, 11 May 1997, 1-0 in 19 moves): 5.Ng5 to 19.c4 as a 45 s story in the look of
`edits/one-move-title` (flat board, black-and-white photo pieces, one red). The machine's own sign: a thin white line of light runs up the board before each of its moves.
Song: Queen St. (sped up), one uncut stretch from 61.854 s to the end of the recording (last bar ends at 107.24 s, silence from 107.3 s), one constant gain, 116.41 bpm, 22 bars.
Beat sync: every ply lands on a drum of the song, bass drum on 1 or clap on 2 and 4 (beat 3 has only a hi-hat and is left out), normally two beats = 1.03 s apart;
only 17...exf5 18.Rxe7 Bxe7 come one beat = 0.52 s after each other. 8.Nxe6, 17.Bf5, 18.Rxe7, 19.c4 and the resignation are on the bass drum on 1.
check.py measures the drums in the song, lists every landing against the nearest one and fails above one frame or off the beat.
Kage was not used: four on the floor at 137 bpm, sub bass, saturated to about -6 dBFS rms and steady partials at 540 / 800-810 Hz, the two tones of the 808 cowbell; that
reads as phonk. This is a judgement from measurements, nobody listened.

    plan.py      the film as data: song grid, landings, lines, red squares, camera
    shots.py     two 3D inserts without a board: the two kings (2.5 - 2.5) and the fallen black king; photo.py renders them with Mitsuba
    board.py, draw.py, film.py      flat board (White at the bottom), type, film look; from edits/one-move-title
    render.py    --beats 0,23,.. | --draft | --range f0,f1 | full, --workers N
    sound.py     song + piece and air sounds; "finals" writes edits/private and edits/out
    check.py     moves = PGN = lichess, claims (Stockfish), captions; "final" also the finished files
    build.sh     everything in order; needs the sprites of edits/queen-for-king, the light meshes of edits/money-carlsen and edits/photo_set/setup.sh

Moves: `edits/games/deepblue-kasparov-1997-g6.pgn`, equal to https://lichess.org/api/study/nkXYPOHc/zhyIQI7f.pgn (downloaded; "1-0 Black resigns" after 19.c4).
The four opening moves before 5.Ng5 are not shown. Every move on the board was played; nothing had to be marked "not played".

Claims
- "the world champion lost to a machine in 19 moves.", "kasparov resigned.", New York, May 1997: the PGN;
  https://www.history.com/this-day-in-history/may-11/deep-blue-defeats-garry-kasparov-in-chess-match
- "game 6 of 6.", "2.5 – 2.5": level after five games, final score 3.5-2.5: https://en.wikipedia.org/wiki/Deep_Blue_versus_Garry_Kasparov ;
  https://www.chess.com/article/view/deep-blue-kasparov-chess
- "win this game, win the match.": follows from 2.5 - 2.5 with one game left (a draw would have made it 3-3).
- "ibm's computer": https://www.ibm.com/history/deep-blue
- "world champion": IBM and Guinness call him the reigning world champion; he held the classical title, the FIDE title was Karpov's at the time.
- "its knight was attacked. it did not step back.": 7...h6 attacks g5; 8.Nxe6. "gave a knight for a pawn": 8.Nxe6 fxe6.
- Stockfish 17, depth 24, for White: 7.N1f3 +0.4, 7...h6 +1.2, 8.Nxe6 +1.2, 10...Kd8 +1.8, 14...Kc8 +2.6, 17.Bf5 +3.1, 18...Bxe7 +4.7, 19.c4 +4.9.
- "his king could never castle.": 10...Kd8 moved the king. "his bishop could not move.": Bf8 has no legal move from 8...Qe7 to 17...exf5.
- "he was a knight up. it did not help.": from 9...fxe6 to 16...Bc6 Black has one knight more, White one pawn more; White stands at +1.8 to +3.3.
- "only one pawn shielded his queen.": between Re1 and Qe7 stands only e6; 17.Bf5 exf5 opens the file. "his queen fell on move 18.": 18.Rxe7 (for a bishop and a rook).
- "he had more pieces and no defence.": final position: Black R R B B N N, White Q R B N; the best reply loses at about +4.9.
- "for the first time, a reigning world champion lost a match to a computer. under tournament conditions": IBM ("first computer system to defeat a reigning world chess
  champion in a match under standard tournament controls"), https://www.ibm.com/history/deep-blue ; https://historyofinformation.com/detail.php?entryid=1372 ;
  Guinness: https://www.guinnessworldrecords.com/world-records/100873-first-computer-to-beat-a-world-chess-champion-under-regular-time-controls (that page is about the single game of 1996).
  The small line is needed: in 1994 he had lost a two-game 25-minute match to Chess Genius (https://en.wikipedia.org/wiki/ChessGenius).
- Not used: "the sacrifice was in its opening book". Search summaries of Wikipedia and chess.com say so, one of them marks it as unsourced.
The web pages were read only as search summaries; the sites themselves could not be opened from the build machine (lichess could).

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
