# eight-years

Bernstein - Capablanca, Moscow 1914 (exhibition game), every ply from 5...O-O to 29...Qb2 0-1, as a 45.8 s black-and-white film with very large type: the sister of `edits/queen-for-king`, same code,
sprites and film look.
Song: All the Stars, one uncut stretch, 184.157 to 229.990 s, one constant gain. Bass drum or snare on every beat (about 0.620 s, measured table in `plan.py`), one ply per beat.
29...Qb2 lies on beat 60 (221.370 s), the strongest blow of the stretch (beats.py).
Ending: the real end of the song. The band stops together at 228.80 s; the film ends 1.19 s into the dying echo (-37 to -47 dB).
The end of this song is also used, with another start, by `edits/double-blunder-2014`; the real end of the other song given for this film, Let Down, by `edits/king-hunt-2007`.
Let Down was the first choice: its beat is 0.486 s, so a move on every beat would be faster than 0.5 s and a move on every second beat (0.97 s) too slow.

    plan.py      beat table, landings, when each picture is on, the game from the PGN
    beats.py     measures the onsets next to every beat, the level per second and the end of the song
    shots.py     the pictures: Hook (one black king stands, white ones lie round him), Father (two kings at a chess table, a small pawn watches), Last (the king has fallen, the pawn stands by him);
                 Queen is the portrait of queen-for-king, mirrored, its plates are read from build/edits/queen-for-king
    photo.py     renders them with Mitsuba at 720x1280 (every 3rd to 8th frame, every frame while a king falls; the rest is optical flow)
    draw.py, board.py, film.py, chalk.py      type and sprites, flat board from Black's side, film look, chalk marks, from queen-for-king
    render.py    SCRIPT (all words; they never move with the camera), giants, camera events, dives, scenes: --beats 0,7.6,.. | --draft | full, --workers N
    full.sh      the full render in parts that survive a restart
    sound.py     song + piece, chalk and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, landings against onsets, claims (Stockfish), caption still for 1.5 s / 2.0 s, squares inside the picture, closing text; "final" also the finished files
    build.sh     everything in order

Moves: `edits/games/bernstein-capablanca-1914.pgn`, typed from memory, legal, 58 plies. No downloadable copy was found on lichess. Compared with web search summaries: moves 1-26 as given by
https://blindfoldchesspodcast.buzzsprout.com/2011001/13474799 and https://chessgame-scala.blogspot.com/2018/06/ossip-bernstein-x-jose-raul-capablanca.html (58 plies, 0-1),
27.Nxc3 Nxc3 28.Rxc3 Rxc3 29.Rxc3 Qb2 by summaries of https://logicalchess.com/director/G_0060.html , https://www.chess.com/article/view/capablancas-surprise ,
https://invisiblechess.substack.com/p/invisible-chess-culture-club-2 ; the position after 29.Rxc3 equals the FEN in https://www.danamackenzie.com/blog/?p=5818 .

Facts (web pages read only as search summaries; the sites cannot be opened from the build machine)
- "he did not lose for eight years. josé capablanca, 1916 - 1924, in serious games": from 10 February 1916 (loss to Chajes) to 21 March 1924 (loss to Réti, New York):
  https://en.wikipedia.org/wiki/Jos%C3%A9_Ra%C3%BAl_Capablanca , https://www.chess.com/blog/kahns/a-century-of-chess-new-york-1916 ,
  https://en.chessbase.com/post/new-york-1924-round-5-capablanca-loses-against-reti (gives another day for the Chajes game). In simultaneous displays he did lose, hence "in serious games".
- "moscow, 1914.": https://en.wikipedia.org/wiki/1914_in_chess (4-5 February 1914, 1.5-0.5). Some pages place the game in St Petersburg.
- "he was 25, playing black.": born 19 November 1888.
- "he learned at four, watching his father play. nobody taught him.": his own account (Munsey's Magazine, 1916); https://en.wikipedia.org/wiki/Jos%C3%A9_Ra%C3%BAl_Capablanca ,
  https://ebsco.com/research-starters/history/jose-raul-capablanca ("without any formal instruction"). A few retellings say five.
- "he called losing “back from dreamland to earth.”", "capablanca, 1920": My Chess Career, first published 1920, so written inside the eight years: "Then I would be beaten, and the lost game would bring me
  back from dreamland to earth." Text as given by the summary of https://saychess.substack.com/p/my-chess-career-newsletter-edition (a reprint of the book);
  a paraphrase of the same passage in https://quotlr.com/author/jose-raul-capablanca . Year: https://stafforini.com/works/capablanca-1920-my-chess-career/ .

Chess (check.py)
- "they traded, piece for piece.": 10...Bxa6 11.Qxa6 (bishops), 12.Bxf6 Nxf6 (bishop and knight), 13.dxc5 bxc5 (pawns). "the game was even.": Stockfish about 0.0 after 17...Bb4.
- "one pawn stood alone.": after 19...dxc4 Black has no pawn on the b or d file. "he pushed it forward.": 22...c3, the same pawn. "white went after it.": 24.Nb3, 25.Nd4, 26.Nb5, which attacks it.
- "white took it.": 27.Nxc3. Stockfish -0.1 before it, about -4 after it. Then a knight for a knight and a rook for a rook; 29...Qb2 takes nothing and can be taken by the queen on e2 (best for White: about -7).
- "if white takes her: mate.", marked "not played": 30.Qxb2 Rd1#. "white resigned.": the score ends 0-1 after 29...Qb2 in a position that is not mate, White to move;
  https://logicalchess.com/director/G_0060.html notes "White resigns in view of ...".

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
