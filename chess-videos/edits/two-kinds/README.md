# two-kinds

Tal - Hecht, Varna Olympiad 1962, as a black-and-white film with very large type, made after edits/queen-for-king. Second version (27 Dec 2026).
Song: music_in/stress-relief-sped-up.mp3, 141.025 s to 182.89 s: the last chord comes on beat 468 (181.84 s) and rings out; one uncut stretch, one constant gain. 41.87 s, 1256 frames.

    plan.py      beat grid (measured kicks), landings, when each picture is on, the plies shown (11.e4 ... 26.Bxa6, none left out)
    words.py     every word on the screen, its place and its time; type stands still on the screen, no camera moves it
    beats.py     measures where the drum hits really are
    shots.py     three 3D pictures: a white queen lying before a black knight; the king who falls off his column; a chess clock, a white king, a lying black king
    photo.py     renders them with Mitsuba (environment and meshes of edits/photo_set) at 810x1440; the frames in between are optical flow
    board.py     the flat board from White's side, moves, captures, the line that was not played
    render.py    captions, giants, camera events, dives, scenes: --beats 363,410,.. | --draft | full, --workers N
    draw.py film.py chalk.py   from edits/queen-for-king (type, sprites, film look, chalk handwriting)
    sound.py     song + quiet piece / air / chalk sounds; "finals" writes edits/private and edits/out
    check.py     moves, prices, engine, landing table, captions; "final" also the finished files
    build.sh     everything in order

Every move lands on an even beat (the kick), two beats = 0.777 s apart. 19.exf6 and 19...bxa4 are on beats 416 and 418, the strongest two hits in a row under the game.
The board grows from its top edge in the punch-ins, so the type above it stays still and both squares of every move stay in the picture. All dives go through something black.
The game has 49 moves; the board stops after 26.Bxa6 and the end is told in words only: "23 moves later, black resigned."
The column and clock pictures were rendered on the clock of the first version (see plan.py); photo.py renders them on that clock.
Red is kept for "mine.", "his queen.", "lose the queen." and the squares a4 and e8/f5.

## Facts and sources
(wikipedia.org, chess.com, chessgames.com could not be opened from here: search summaries only.)

- "There are two kinds of sacrifices: correct ones, and mine." Wording differs: Goodreads and chess.com ("two types ... correct ones, and mine"); Edward Winter,
  chesshistory.com/winter/extra/sacrifices.html ("two kinds of sacrifices - sound ones, and mine", and Bjelica's garbled "corrects ones"). Marked "as reported" on screen.
- Varna, 6 October 1962, round 9, 1-0: lichess study KJ5Vxrwu/OSAqVA4u (PGN), chess.com (S. Copeland), books.chessbase.com. Born 9 November 1936 (Wikipedia, chess.com): 25 that day.
- "at 23 he was world champion. for one year.": beat Botvinnik 15 March - 7 May 1960, lost the return match 15 March - 13 May 1961 (Wikipedia, ChessBase).
- "30 years later he beat kasparov." (credit: moscow blitz 1992): 28 May 1992 (ChessBase "Triumph and Tragedy", chess.com biography; Kasparov, quoted on a chess.com forum, calls it
  his only defeat there). Other accounts say the game was decided on time; the film only says that he won.
- "he never stopped playing.": Barcelona in spring 1992 (chess24) and Moscow on 28 May 1992 (ChessBase).

## Chess claims (all recomputed by check.py)
- "he gave a pawn.": 13.c5 dxc5; after 14.dxe5 Qxe5 White is one pawn down.
- "he hid his king.": 16.O-O.
- "he gave his queen.": 18...b5 attacks her, 19.exf6 takes a knight and leaves her there, 19...bxa4 takes her. (Stockfish: 19.exf6 is sound, 19.Qb3 a little higher; about +1.2 once she is taken.)
- "take the bishop, lose the queen." (not played): 21...Qxf5 22.Nd6+ hits king and queen.
- "he took black's queen.": 22.Bxe6. "he offered two more pieces.": after 24.Bc4 the knight on d6 and the bishop on c4 can both be taken.
- 23 moves lie between 26.Bxa6 and 49.Rg5. The PGN says only 1-0; there is no mate on the board, so Black resigned.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
