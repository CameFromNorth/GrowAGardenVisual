# polgar-2002

Judit Polgar - Garry Kasparov, Russia vs. the Rest of the World (rapid), Moscow, 9 September 2002, round 5, 1-0: 30.Re6 to 42...Kc8 as a 38.9 s story in the look of
`edits/one-move-title` / `edits/the-machine-1997` (flat board, black-and-white photo pieces, one red). The white queen of the two 3D inserts stands for her, the black king for him.

Song: Let Down (sped up), one uncut stretch, 198.898 to 237.831 s, one constant gain. It is played by hand (beats 0.47-0.51 s apart), so `plan.py` holds a measured table of beats and no
formula. Every ply lands on a bass drum (every second beat; error at most 25 ms, see check.py). 42.Rxg7 lies on the strongest blow of the stretch (226.87 s: +16 dB in the bass out of a gap),
39.Rcc7 on 221.06 s, "kasparov resigned." on the last blow of the band (232.76 s).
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

Moves: `edits/games/polgar-kasparov-2002.pgn`, equal to https://lichess.org/api/study/NjLr1hFX.pgn (downloaded) up to 42...Kc8. The study goes on with 43.Rxa7 Kb8 44.Raf7, a line of its author;
other sources end with 42...Kc8 1-0. The film starts at move 30; the 29 moves before it are not shown.
Not played, and marked so on screen: 42...a5 43.Rb8#.

Claims. Apart from lichess the web pages were read only as search summaries; the sites could not be opened from the build machine.
- "no woman had ever beaten the world number one.", "the first woman to beat the world number one: judit polgar.", "in a competitive game": search summary of
  https://www.chess.com/article/view/judit-polgar-vs-garry-kasparov-1-0 ("Never before had a woman beaten the world's No. 1 in competitive play"); Wikipedia: "the only woman to have won a game
  against a reigning world number one player (Garry Kasparov, in 2002)", https://en.wikipedia.org/wiki/Judit_Polg%C3%A1r . Secondary sources; none was found that disputes it. It was a rapid game.
- "her wins against him: 0": all time controls 20 games, 15 wins for him, four draws, one win for her, this one: the same chess.com article;
  https://en.chessbase.com/post/touch-move-polgar-kasparov-controversy
- "moscow, 2002": https://en.chessbase.com/post/20-years-ago-russia-vs-the-rest-of-the-world ; https://olimpbase.org/2002g/2002in.html
- "26 years old": born 23 July 1976 (Wikipedia). "world number one": rated 2838, No. 1 (chess.com, chessbase).
- "kasparov resigned.": search summaries of game pages ("42 Rxg7 Kc8 Black resigns") and of Wikipedia ("two pawns down, Kasparov resigned"; at the end he is one pawn down and the second, a7, is attacked).
- "the queens were off by move 8.": 8.Qxd8+ Kxd8; https://www.spectator.co.uk/?p=60740
- "he gave check after check.": 32...Rh3+ 33...Rh2+ 34...R2h3+. "her king just walked forward.": g3-g2-f3-e4.
- "his king had one square left.": from 37.Rd7 to 38...Rf8 his king can go only to a8 (red). "two rooks. one rank.", "his king could not leave the back rank.": from 39.Rcc7 to the end.
- "if he saves his pawn, it is mate.": Rb7 attacks a7; 42...a5 43.Rb8# (python-chess, Stockfish: mate in 1).
- Stockfish 17, depth 22, for White: 29...cxd6 +2.3, 37.Rd7 +3.8, 39.Rcc7 +4.1, 42.Rxg7 +4.3, 42...Kc8 +4.4.
- Not used: that the Berlin was the opening he could not break in 2000 (true for the four Berlin games of that match, all drawn, but there was no room for it).

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
