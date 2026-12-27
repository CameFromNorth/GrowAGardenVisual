# eleven-years-old

Gukesh - Ding Liren, world championship 2024, game 11 (8 December 2024, 1-0), told like edits/queen-for-king: a black-and-white film with very large type about a
person. At 11 he said on camera that he wanted to become the youngest world chess champion; at 18 he was. 43.8 s, 1315 frames.
Song: High Hopes (sped up), 127.778-171.61 s, uncut, one gain; it ends with the real end of the song (last chord 170.37 s, it rings out by itself).

    plan.py      measured beats, landings, when each picture is on, the game from the PGN (shown from 11.g3)
    beats.py     how the beats were measured
    shots.py     the four 3D pictures: pawn with a king's shadow, seventeen strokes, his queen, king with a pawn's shadow
    photo.py     renders them (Mitsuba, environment of edits/photo_set); every 6th frame, the frames between are moved with the known camera and mixed; every frame while the black king falls
    draw.py      numba kernels, type, pieces (sprites of build/edits/queen-for-king, only read)
    board.py     the flat board from White's side, moves, captures, and the line that was not played
    chalk.py     chalk grain and handwriting        film.py  tone curve, grain, dust, gate weave
    render.py    captions, giants, camera events, dives, shadows, scenes: --beats 29,41.. | --draft | full, --workers N
    segments.sh  the full picture in ten resumable pieces, joined and brought under 60 MB
    sound.py     song + piece, chalk and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, engine, landings against the song, captions; "final" also checks the finished files
    build.sh     everything in order

The shadows on the wall are drawn: the pictures are rendered with and without the piece, the wall is taken from the second and gets the outline of the other piece.

## The words and their sources
Web pages could only be read as search summaries (the network blocks them), at least two agree on each fact.

- "i want to become the youngest world chess champion." - gukesh, age 11: interview with Sagar Shah (ChessBase India), 2017, after he won the national under-11
  title. This wording: Inshorts, The Wire ("The Boy Who Foretold His Future"), Free Press Journal headline; other reports have the same sentence with another word order.
- at 12 he missed the record for youngest grandmaster by 17 days: 15 January 2019, 12 years 7 months 17 days against Karjakin's 12 years 7 months 0 days
  (chess.com, ESPN; one ChessBase article says 19 days). Born 29 May 2006, so 12 and later 18.
- at 18 he faced the champion, singapore 2024: Ding Liren was the title holder (Al Jazeera, NBC, chess.com). seven draws in a row: games 4 to 10 (ChessBase, FIDE).
- he gave away a pawn: 22.Nc2 leaves the pawn on b6, 22...Qxb6 takes it, nothing is taken back for it before the last move. It opened the b-file down to b7 (one road).
- the champion had 7 minutes left: Ding's clock after 25...Rb8 was 7:50, after 28...Qc8 7:14 (clock times of the lichess broadcast); twelve moves to the time control.
- two rooks on one road: 24.Rb5 and 28.Rdb1. one wrong move: 28...Qc8, from +0.6 to +5.2 (Stockfish, check.py).
- his queen took a knight: 29.Qxc6. black resigned: after 29.Qxc6. The real price: 29...Qxc6 30.Bxc6 leaves White a knight up.
- not played: 29...bxc6 30.Rxb8, the queen on c8 is pinned to her king and lost for the rook.
- at 18 he became the youngest world chess champion, undisputed title, december 2024: 12 December 2024, 18 years 195 days. "undisputed" because Ponomariov won
  the split FIDE title of 2002 at 18, a little younger. Before him: Kasparov at 22 (chess.com, SI, Al Jazeera).

"every road was closed" and "children say things like that" are the poem, not facts.  PGN: lichess masters database (bakL4Djg), same moves in the lichess broadcast (z3yejSAa).

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`. The version with the song is never committed.
