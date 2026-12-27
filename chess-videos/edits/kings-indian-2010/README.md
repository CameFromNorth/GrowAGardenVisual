# kings-indian-2010

So - Nakamura, Sinquefield Cup, St. Louis, 29 August 2015 (a King's Indian; the folder keeps the name of the job, which first meant Gelfand - Nakamura 2010).
Every ply from 18.Nb5 to 39...Qg5#, a real mate on the board, as a 38.4 s black-and-white film with very large type: a sister of `edits/queen-for-king` and `edits/eight-years`, same code, sprites and film look.
Gelfand - Nakamura 2010 was dropped: White resigned there a few points behind (Stockfish about -3.8 for White) with no mate near, so its end cannot be shown clearly, and its offered queen could not be taken.

Song: Night Dancer (slowed, "best part"), one uncut stretch, 16.250 to 54.683 s, one constant gain. 16.28 s is where the bass comes in (before it the song has no drums); the end is the end of the file:
last strokes at 52.88 and 54.06 s, then the recording dies away. `edits/king-hunt-2017` used 25.6-54.7 s of it: the file is 54.8 s long, so a stretch with drums that reaches the end must share it.
A beat is about 0.591 s, one ply per beat; 37...Rf6+, 38...Ne4+ and 39...Qg5# take two beats, for clarity. The first rook falls on beat 38 (38.706 s), the strongest blow between beat 25 and the mate.

    plan.py      beat table, landings, when each picture is on, the game from the PGN
    beats.py     measures the onsets next to every beat, the level per second and the end of the song
    shots.py     the three pictures: Hook (two black rooks fall before the white king), Team (three bishops and a small pawn), Last (the pawn by the fallen white king, in colour)
    photo.py     renders them with Mitsuba at 720x1280 (every 8th frame, every frame while the rook falls; the rest is optical flow)
    board.py     flat board from Black's side; marks() = the crosses round the mated king
    draw.py, film.py      type and sprites, film look, from queen-for-king
    render.py    SCRIPT (all words), giants, camera events, dives, scenes: --beats 0,7.6,.. | --draft | full, --workers N
    full.sh      the full render in parts that survive a restart
    sound.py     song + piece and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, landings against onsets, what was given, the mate square by square, captions, squares inside the picture, the still final position; "final" also the finished files
    build.sh     everything in order

Moves: `edits/games/so-nakamura-2015.pgn` from the lichess masters database, https://explorer.lichess.ovh/masters/pgn/uoBA8u3I . Second source for the end (37.Kg6 Rf6+ 38.Kxf6 Ne4+ 39.Kg6 Qg5#), as a search summary:
https://www.chessworld.net/chessclubs/videos_showone.asp?v=_YMonQsc54Y and https://en.chessbase.com/post/sinquefield-06-nakamura-brilliant (which calls 37...Rf6+ pretty but not the only way to win). Result, round and mate: https://en.wikipedia.org/wiki/Hikaru_Nakamura (page opened: "Having sacrificed a whole rook, Nakamura chases the white king up the board to give mate"),
https://www.chessgames.com/perl/chessgame?gid=1800188 and https://www.spectator.co.uk/article/checkmate-me-in-st-louis (search summaries).

Facts ("summary" = the page could only be read as a web search summary)
- "his brother's team needed a fourth player. he was seven. he filled in.": May 1995, the school team of his older brother Asuka: https://www.chess.com/article/view/the-nakamura-brothers (summary);
  https://davidkushner.com/article/im-not-bobby-fischer/ (summary: the coach "drafted Hikaru"). Born 9 December 1987 (Wikipedia, opened), so 7 in May 1995.
- "st. louis, 2015. twenty years later, he played black.": May 1995 to 29 August 2015; PGN.
- "he told a camera it would be mate." (marked "as reported"): the players' "confessional booth" with its live camera (https://www.stlpr.org/arts/2015-08-26/third-sinquefield-cup-highlights-competitions-growth , summary);
  https://www.chess.com/news/view/nakamura-blasts-sos-preparation-vachier-lagrave-also-gets-closer-7741 (summary: he "prophesied" that he was going to checkmate So);
  https://www.chessgames.com/perl/chessgame?gid=1800188&kpage=3 (summary of a reader's comment: "I'm going to mate So"). The wording differs, and the summaries do not agree on whether he said it before or during the game: the film names no moment.

Chess (check.py)
- "both rooks for one king": 30...hxg3 left the rook on f1 to be taken (30...Rxd1 was possible), 31.Rxf1; 37...Rf6+ 38.Kxf6 (White's only legal move). Black's pieces taken from 28.Rxd7 on: bishop, rook, rook.
  Taken by Black from there: bishop g3, pawn g5. At the end Black is 9 points behind, has no rook left, and it is mate.
- "the white king had to walk.": g2, h3, g4, f5, g6, f6, g6; every one of these moves answers a check.
- "mate.": 39...Qg5#. f5 h5 h6 queen; f6 queen and knight e4; g7 queen and king; f7 h7 king g8; the queen on g5 is guarded by Be3, Nf3, Ne4.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
