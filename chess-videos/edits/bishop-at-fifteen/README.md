# bishop-at-fifteen

Bobby Fischer - Samuel Reshevsky, US Championship 1958/59, New York: every ply from 3...cxd4 to 12.Qxd8, as a 46.9 s black-and-white film with very large type. A sister of
`edits/queen-for-king` and `edits/eight-years`: same code, sprites and film look. What happened after 12.Qxd8 is told in words only.
Song: After Dark, one uncut stretch, 94.299 to 141.199 s, one constant gain, 140 beats a minute. A stroke of the drums comes on every second beat (0.857 s): the moves of the opening use each of
them, from the sacrifice on every move lands on a heavy one (every fourth beat). 10.Bxf7+ lies on beat 44 (113.186 s), the first stroke of a 64-beat section: it breaks in harder than any other of
the stretch (15.9 dB above the 0.09 s before it, the next one 10.6 dB). Ending: that section ends at 140.614 s. The drums stop after 138.90 s (heavy) and 139.76 s (light), the chord dies away;
the film ends 0.58 s after the section, before anything new sounds. The song's own end was not free: `second-queen-2013` (222.7-251.7 s) and `one-move-title` (185.1-209.2 and 208.3-252.0 s).

    plan.py      beats, landings, when each picture is on, the game from the PGN, the line that was not played
    beats.py     measures the onsets next to every beat, how hard each heavy stroke breaks in, the level per second, the end
    shots.py     three 3D pictures: Hook (a white bishop falls before a black king), Alone (one pawn on both sides of a chess table, a double exposure), King (the black king falls, the pawn stands, evening)
    photo.py     renders them with Mitsuba at 720x1280 (every 6th or 8th frame, every frame while a piece falls; the rest is optical flow)
    draw.py, board.py, film.py, chalk.py      type and sprites, flat board from White's side with the marks round the queen, film look, chalk
    render.py    SCRIPT (all words; they never move with the camera), giants, camera events, dives, scenes: --beats 0,7.6,.. | --draft | full, --workers N
    full.sh      the full render in parts that survive a restart
    sound.py     song + piece, chalk and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, landings against onsets, claims (python-chess, Stockfish), still times, captions, squares inside the picture; "final" also the finished files
    build.sh     everything in order

Moves: `edits/games/fischer-reshevsky-1958.pgn`, from https://lichess.org/study/PsdAFTGJ/j6OrSBIp (opened), 83 plies, all legal. The study leaves the result open; 1-0 in 42 moves is the
chessgames.com crosstable (https://chessgames.com/perl/chess.pl?tid=79925, search summary). Moves 1-12 also in search summaries of https://lichess.org/video/0qVYC4sa1Pg and
https://jeromegambit.blogspot.com/search/label/Reshevsky . The game is not in the lichess masters database. Opened directly: lichess.org, en.wikipedia.org. Blocked: chess.com, chessgames.com
(both 403), 365chess, chessbase, blogspot: search summaries only.

Facts
- "bobby fischer gave his bishop at fifteen.": born 9 March 1943 (https://en.wikipedia.org/wiki/Bobby_Fischer); the tournament ran from 18 December 1958 to 4 January 1959 (chessbase,
  https://en.chessbase.com/post/bobby-fischer-second-us-champion-title-1959), so he was 15 on every day of it. A newspaper of 25 December 1958 reports the game as played on Wednesday
  (https://bobby-fischer-1958.blogspot.com/2018/03/teen-ager-wins-from-chess-ace-fischer.html), the 24th; only one source, so the film says "1958".
- "he learned at six and played against himself.": Wikipedia ("In March 1949, six-year-old Bobby ... left to play many of his first games against himself"); the same in summaries of chess.com
  (https://www.chess.com/clubs/forum/view/bobby-fischer-the-bad-boy-of-chess, https://www.chess.com/article/he-learned-directly-from-god). One chess.com article doubts the usual account of the age.
- "a man with six u.s. titles": Reshevsky won in 1936, 1938, 1940, 1941, 1942, 1946 (and once more in 1969): https://en.wikipedia.org/wiki/Samuel_Reshevsky ,
  https://en.wikipedia.org/wiki/U.S._Chess_Championship . "u.s. titles" means the national championship.
- "black played on thirty more moves. black resigned.": Black made 30 moves after 12.Qxd8 (12...Nc6 to 41...Rxb7). The end is no mate; the study says "stubbornly played on until move 42 before
  throwing in the towel", a summary of a chess.com blog "finally admitting defeat on move 42", the newspaper above "resigned after 41 moves".
- "he won the title, still fifteen.": first with 8.5/11, decided on 4 January 1959 (Wikipedia, chessbase).
- Not used: that he knew the trap from a Russian magazine. The analysis was in print (Shakhmatny Bulletin 1958), but nothing found shows that he had read it.

Chess (check.py)
- "his bishop aimed at the king.": 7.Bc4, the diagonal c4-f7-g8. "a knight attacked it.": 8...Na5, bishop on b3.
- "he gave it up for one pawn.": 10.Bxf7+ takes a pawn, 10...Kxf7 takes the bishop.
- "the black queen was trapped.": after 11.Ne6 the knight attacks d8; she has two squares, c7 (the knight takes) and b6 (the bishop on e3 takes). Every answer loses: Stockfish about +4 or more for White.
- "if the king took the knight: mate in five.", marked "not played": 11...Kxe6 12.Qd5+ Kf5 (the only legal move), then Stockfish finds mate in five (13.g4+).
- "a pawn took the knight.": 11...dxe6. "black lost the queen.": 12.Qxd8. In all he gave a bishop and a knight for a pawn and the queen.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
