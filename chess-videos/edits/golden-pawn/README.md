# golden-pawn

Charousek - Wollner, Kaschau 1893, all 37 plies, told from the smallest piece: White's e-pawn is gold and lights the board, the squares he has crossed turn to gold,
he becomes a queen on the entry of the bass, is taken one move later, and the mate goes through the square he left.
Song: `music_in/high-hopes-sped-up.mp3` **from 5.032 s (0:05) to 41.965 s**, uncut, one constant gain, 180.4 bpm (beat k at .073 + k * .33259 s). One ply every two beats (.665 s);
18.fxe8=Q+ lands on beat 96 = 32.00 s of the song (26.97 s of the film), where the bass chorus enters; mate at 30.96 s.

    plan.py     the film as data: song grid, landings, golden squares, lines, camera, light
    photo.py    Mitsuba, colour: gold pieces for the board, Hall (first and last picture: the pawn and the shadow of a queen), Crown (the golden queen)
    draw.py     sprites, type, the stone board and the gold inlay, the finish, in linear light
    render.py   flat board, light, embers, dives: --beats 26,96.5 --name x | --draft | --range f0,f1 | --workers N
    sound.py    song + piece, air and bell sounds; "finals" writes edits/private and edits/out
    check.py    moves, claims, reading times, words against pieces; "final" also the finished files
    build.sh    everything in order

The camera changes in the board part keep the upper edge of the board in place, so the words stay free. White's and Black's pieces are the photographs of `edits/queen-for-king`.

Claims (all proved in `check.py`)
- "one move. then he waited.": 1.e4, then no move of his before move 10.
- "the others fought and fell.": both sides lost pawns, White a knight, before 10.e5.
- "in three steps he took a rook.": 10.e5 11.e6 12.exf7+.
- "one step from the end, he had to stop.": on f7 he had no legal move from move 13 until the queen gave herself up.
- "the queen gave her life to let him through.": only after 17.Qe8+ Rxe8 can he take on e8.
- "for one move.": the very next move, 18...Bxe8, takes him.
- "through the door he left open.": 19.Bxd6 is double check from d6 and f1, along the f-file; with a pawn still on f7 it would not be mate (19...cxd6, among others).

Game: `edits/games/charousek-wollner-1893.pgn`; the finish 17.Qe8+ Rxe8 18.fxe8=Q+ Bxe8 19.Bxd6 mate was compared by web search with published scores
(GameKnot annotation 31546 and others). The first name of Wollner, the exact day and the kind of game are not on screen because sources differ or are silent.

Not made: the "2.13 seconds" trend (Nakamura at the board of Keymer - Carlsen, World Cup 2023). No source we could open names the position he saw, and the 2.13 s is a stopwatch the editors added.

Font: Young Serif (The Young Serif Project Authors), SIL OFL 1.1, `fonts/OFL-YoungSerif.txt`. Everything else was made for this channel. The version with the song is never committed.
