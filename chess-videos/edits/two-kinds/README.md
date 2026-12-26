# two-kinds

Tal - Hecht, Varna Olympiad 1962, as a black-and-white film with very large type, made after edits/queen-for-king. Song: Stress Relief (sped up),
141.025 s to the real end of the file's music (last chord on beat 468, 181.8 s, rings out until 183.06 s), one uncut stretch, one constant gain. 42.03 s, 1261 frames.

    plan.py      beat grid (measured kicks), landings, when each picture is on, the plies shown (13.c5 ... 26.Bxa6, then a marked jump to 49.Rg5)
    beats.py     measures where the drum hits really are
    shots.py     three 3D pictures: a white queen lying before a black knight; the king who falls off his column; a chess clock, a white king, a lying black king
    photo.py     renders them with Mitsuba (environment and meshes of edits/photo_set) at 810x1440; the frames in between are optical flow
    board.py     the flat board from White's side, moves, captures, the line that was not played
    render.py    captions, giants, camera events, dives, scenes: --beats 363,410,.. | --draft | full, --workers N
    draw.py film.py chalk.py   from edits/queen-for-king (type, sprites, film look, chalk handwriting)
    sound.py     song + quiet piece / air / chalk sounds; "finals" writes edits/private and edits/out
    check.py     moves, prices, engine, landing table, captions; "final" also the finished files
    build.sh     everything in order

Every move lands on an even beat (the kick), two beats = 0.777 s apart. Red is kept for "mine.", "his queen", "fork.", "and his." and the squares a4 and e8/f5.

## Facts and sources
(wikipedia.org, chess.com, chessgames.com could not be opened from here: search summaries only.)

- "There are two kinds of sacrifices: correct ones, and mine." Wording differs: Goodreads and chess.com ("two types ... correct ones, and mine"); Edward Winter,
  chesshistory.com/winter/extra/sacrifices.html ("two kinds of sacrifices - sound ones, and mine", and Bjelica's garbled "corrects ones"). Marked "as reported" on screen.
- Varna, 6 October 1962, round 9, 1-0: lichess study KJ5Vxrwu/OSAqVA4u (PGN), chess.com (S. Copeland), books.chessbase.com. Born 9 November 1936 (Wikipedia, chess.com): 25 that day.
- "two years earlier, he was world champion. it lasted one year.": beat Botvinnik 15 March - 7 May 1960, lost the return match 15 March - 13 May 1961 (Wikipedia, ChessBase).
- "30 years later, he beat kasparov. moscow blitz, may 1992": 28 May 1992 (ChessBase "Triumph and Tragedy", chess.com biography; Kasparov, quoted on a chess.com forum, calls it
  his only defeat there). Other accounts say the game was decided on time; the film only says that he won.
- "a month later he was gone.": 28 June 1992 (chess.com, ChessBase); one Wikipedia version has 27 June. Nothing about illness is said.
- "he never stopped playing.": Barcelona in spring 1992 (chess24) and Moscow on 28 May 1992 (ChessBase).

## Chess claims (all recomputed by check.py)
- "he gave away a pawn": after 13.c5 dxc5 14.dxe5 Qxe5 White is one pawn down.
- "his queen for a knight": 19.exf6 takes the knight, 19...bxa4 the queen. "the black queen for a bishop": 21...Nxh4 takes a bishop, 22.Bxe6 the queen.
- "if black takes it: fork." (not played): 21...Qxf5 22.Nd6+. "a knight for a bishop": 25...Kxd6 26.Bxa6.
- "a correct one": Stockfish keeps White at about equal or better after 19.exf6 (19.Qb3 is a little higher) and at about +1.2 once the queen is taken. Sound, not "the best move".
- 23 moves lie between 26.Bxa6 and 49.Rg5. The PGN says only 1-0; there is no mate on the board, so Black resigned.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
