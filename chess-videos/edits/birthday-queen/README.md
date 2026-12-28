# birthday-queen

Carlsen - Karjakin, World Championship 2016, New York, fourth rapid tiebreak game, 30 November 2016: every ply from 34.Nb5 to the last move 50.Qh6+ (1-0), as a 44.4 s black-and-white film with
very large type: the sister of `edits/queen-for-king` and `edits/eight-years`, same code, sprites and film look. New: the pictures stand in one room (white wall, black panel), with a birthday cake.
Song: Another Love (sped up), one uncut stretch, 103.657 to 148.090 s, one constant gain. A drum on every beat (about 0.406 s, measured table in `plan.py`), one ply on every second beat (0.79-0.84 s).
50.Qh6+ lies on beat 82 (137.14 s), the strongest blow of the stretch (beats.py). The stretch ends before 166.93 s, where `edits/bishop-h3-1998` begins; that film uses the end of the song.
Ending: a sung line ends just before 147.74 s, the first beat of four new bars; the film ends 0.35 s after that blow. The band does not stop there: there is no rest in the unused part of this song.

    plan.py      beat table, landings, when each picture is on, the game from the PGN
    beats.py     measures the onsets next to every beat, the level per second and the end
    shots.py     the pictures: Hook (his queen tipped against the wall, a cake with 26 candles), Sister (a tall queen and a small king at a chess table), Last (king, queen and cake, in colour)
    photo.py     renders them with Mitsuba at 720x1280 (every 8th frame; the rest is optical flow); flame.ply is the flame of a candle
    draw.py, board.py, film.py, chalk.py      type and sprites, flat board from White's side with the mate line, film look, chalk marks
    render.py    SCRIPT (all words), giants, camera events, dives, scenes: --beats 0,7.6,.. | --draft | full, --workers N
    full.sh      the full render in parts that survive a restart
    sound.py     song + piece, chalk and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, landings against onsets, claims (python-chess, Stockfish), captions, mate picture, squares inside the picture; "final" also the finished files
    build.sh     everything in order

Moves: `edits/games/carlsen-karjakin-2016-g4.pgn`, 99 plies. Identical in the lichess masters database (game NGBXjX1e) and in https://en.wikipedia.org/wiki/World_Chess_Championship_2016 (page opened).

Facts (W = Wikipedia page opened and read; S = only the search summary of the page; www.chess.com, www.chessgames.com and the lichess blog answered 403)
- "magnus gave his queen on his birthday.", "30 november 2016", "he turned 26 that day.": born 30 November 1990, W https://en.wikipedia.org/wiki/Magnus_Carlsen ;
  S https://en.chessbase.com/post/newsblog-wcc-carlsen-karjakin-2016-11-30-en , https://chess24.com/en/read/news/carlsen-karjakin-tiebreaks-magnus-still-the-champ .
- "he studied chess to beat his big sister.": W https://en.wikipedia.org/wiki/Magnus_Carlsen ("his original motivation to study chess seriously was a desire to be able to beat his elder sister");
  S his own words in https://gulfnews.com/sport/family-matters-led-to-magnus-carlsen-becoming-king-1.1287887 and in the Spiegel interview ("I think I wanted to beat her at it").
- "new york, 2016: the world title.": 6-6 after the classical games, then four rapid games, W https://en.wikipedia.org/wiki/World_Chess_Championship_2016 .
- "a draw was enough for him.", "black had to win.": two draws and a win for Carlsen before this game, so a draw gave him 2.5 of 4; W the same page: Karjakin "needed to win the game to avoid losing the match".
- "black resigned.": 1-0 after 50.Qh6+ in a position that is not mate; W, and S https://theweekinchess.com/chessnews/events/world-chess-championship-2016/magnus-carlsen-retains-world-championship-title-with-a-spectacular-final-move .
- "they sang him happy birthday.": S https://www.chess.com/news/view/carlsen-wins-rapid-playoff-defends-world-championship-7236 , https://amp.cnn.com/cnn/2016/12/02/sport/magnus-carlsen-sergey-karjakin-chess ,
  https://www.cbsnews.com/newyork/news/world-chess-champion , https://chess24.com/en/read/news/carlsen-karjakin-tiebreaks-magnus-still-the-champ (they differ on whether it was in the hall or at the press conference).

Chess (check.py)
- "he gave his queen.": 50.Qh6+ puts her where Black must take her: his only two legal moves are Kxh6 and gxh6. Back for her comes mate in one: 50...Kxh6 51.Rh8# or 50...gxh6 51.Rxf7#. He resigned, so she was never taken.
- "if black takes her: mate.", marked "not played": 50...gxh6 51.Rxf7#. This one is shown because the rook's line to the king runs along the empty square g7 and four of the five closed squares are empty.
- "black gave a rook for a knight and two pawns.": 34...Rxb3 (pawn), 35...Qxc4 (pawn), 36.Nxb3 (rook) Qxb3 (knight).
- "a small pawn stepped up.": 39.h5. In the mate this pawn closes g6.
- "he lined up both rooks.": 45.Rf5 and 46.Rc1; they give the mate from c8 and f7.
- "one more move and he was lost.": 48...Qf2 threatens Qg2 mate.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
