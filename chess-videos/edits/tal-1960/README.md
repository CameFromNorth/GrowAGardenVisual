# tal-1960

Mikhail Botvinnik - Mikhail Tal, World Championship 1960, game 6 (Moscow, 26 March 1960), told in 41.7 s around Tal's knight sacrifice 21...Nf4,
in the look of `edits/one-move-title` (flat board, black-and-white photo pieces, one red, dark room). Code from `edits/spassky-applauds`.
On the board: 16.Be3 to 29...Rxc1, a cut (moves 30 to 46 are left out, the caption says "he fought until move 47."), 46...Kd4 47.Rd7+, White resigns.
Song: My Jealousy (sped up), 144 bpm, one uncut stretch from 40.277 s to 81.944 s (the file ends at 81.990 s), one constant gain.
The band stops on beat 192 (end of a 16-bar section); "he was 23." lands one beat before, the last sound rings out under it.
The bass is silent on beats 125 and 126 (the light goes out) and comes back on 127, where 21...Nf4 lands.

    plan.py      the film as data: song grid, landings (whole beats, two = 0.83 s apart or more), the move not played, words, red squares, camera
    shots.py     two 3D inserts without a board: the two kings (2 - 3) and the white king on the floor; photo.py renders them with Mitsuba
    board.py, draw.py, film.py      flat board (White at the bottom), type, film look
    render.py    --beats=96,127.5,.. | --draft | full, --workers N
    sound.py     song + piece and air sounds; "finals" writes edits/private and edits/out
    check.py     moves = PGN, claims (material, Stockfish), captions, every landing against the measured drums (limit 33 ms); "final" also the finished files
    build.sh     everything in order; needs the sprites of edits/queen-for-king, the light meshes of edits/money-carlsen and edits/photo_set/setup.sh

PGN: `edits/games/botvinnik-tal-1960-g6.pgn`. The game is not in the lichess masters explorer; the score was taken from the lichess.org study
https://lichess.org/study/wC9lnnUr/HLu1C90Y (whole match, account Lichess) and is identical, all 93 plies, to a second study by another author, https://lichess.org/study/KJ5Vxrwu/Vzdn8jU5 .

## Claims
The two lichess studies were read in full; the other pages only as search results (blocked on the build machine).
- "the crowd got so loud, they moved the game off the stage." / "the hall was too loud. so they played on backstage.": the game was moved to a back room because of the noise:
  https://en.wikipedia.org/wiki/World_Chess_Championship_1960 , https://www.chessgames.com/perl/chessgame?gid=1032537 (arbiters Stahlberg and Golombek "transferred the game backstage"),
  https://www.standpointmag.co.uk/chess-may-10-dominic-lawson-the-satirist-and-the-engineer-mikhail-tal/ (a small room backstage), study KJ5Vxrwu (after Kasparov: Botvinnik's second Goldberg asked for it).
  The sources differ on the moment (24...f3, or after 28.Kg1) and on who asked. The film names neither; its line stands over 27...Be5+ to 29...Rxc1, not right after 21...Nf4.
- "2 – 3": Tal won game 1, games 2 to 5 were drawn: study KJ5Vxrwu ("after four draws"), table in https://en.wikipedia.org/wiki/World_Chess_Championship_1960
- "they called him the magician from riga.": https://worldchesshof.org/inductee/mikhail-tal/ , https://www.academiatal.com/en/blog/mikhail-tal
- "tal won the match. 12.5 – 8.5": 15 March to 7 May 1960, +6 -2 =13, https://en.wikipedia.org/wiki/World_Chess_Championship_1960
- "the youngest champion the world had seen. he was 23.": youngest up to that time (Kasparov was younger in 1985): https://en.wikipedia.org/wiki/Mikhail_Tal , https://www.chess.com/players/mikhail-tal
- "botvinnik resigned.": after his own 47.Rd7+ (study KJ5Vxrwu). The falling king is a picture for it.

## Chess (check.py; Stockfish 17, depth 23, White's side; White = Botvinnik)
- "but the champion stood better.": about +1.0 from 19...f5 on. "the knight should step back.": the first choice before 21...Nf4 is 21...Nf6 (+0.9).
- Was 21...Nf4 sound? Not the best move, but it cost little: about +1.1 with best play (23.a3!), a clear edge for White, no refutation. 23.Bd2 already gave it all away (about 0).
- 24...f3 was objectively a mistake (24...Bxb1 about +0.6). "only one move won: not played": 25.Bxf3 (about +2.1), every other move loses.
- 25.Rxb2 took the queen and lost: about -2.7. "a piece ahead. and lost.": after 25...fxe2 White has a knight more, Black two pawns, about -2.9.
- "a whole knight for one pawn. two.": material after 22...exf4 and 23...Qxb2.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
