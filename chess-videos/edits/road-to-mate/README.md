# road-to-mate

Paul Morphy - Duke Karl of Brunswick and Count Isouard (consulting), Paris 1858, the "Opera Game": 8.Nc3 to 17.Rd8# in 41.8 s, in the look of
`edits/one-move-title` (flat board, black-and-white photo pieces, dark room), with green and a little gold instead of red.
Idea (the owner's): the "Loki walk" as the road to mate. The queen walks up the b-file and is taken on the last beat before the drop; on the drop the rook walks up the
d-file (3D insert, a separate job in `insert3d/`) and sits down on d8. No film footage, images, names or quotes from the series are used.
Song: Snowman, one uncut stretch from 122.494 s to 164.294 s, one constant gain; it ends with the song itself: the last note is at 162.85 s, then it rings out.
Kick on the even pulses, clap on the odd ones, 0.858 s apart; every move lands on one of them (check.py measures the hits in the song and lists every landing).

    plan.py      the film as data: song grid, landings, lines, green squares, camera, strands, the slot of the insert
    strands.py   the threads of light: real lines of the position, the two roads, the tree with its crown and roots
    board.py, draw.py, film.py      flat board (White at the bottom), type, film look; from edits/one-move-title
    render.py    --beats=-24,0.05,.. | --part all | --part b (only the insert), --part join
    sound.py     song + piece and air sounds; "finals" writes edits/private and edits/out
    check.py     moves = PGN = printed score, claims, beats, strands, captions; "final" also the finished files
    build.sh     everything in order; needs the sprites of edits/queen-for-king

## The slot of the 3D insert
Film frames 644 to 927 (284 frames, 30 fps). Until the clip exists a 2D stand-in fills it (dimmed board, the rook glides up the d-file).

| pulse | film s | film frame | clip s | clip frame | what |
|---|---|---|---|---|---|
| 0 | 21.480 | 644 | 0.000 | 0 | slot starts = the drop: he grips the strands |
| 1 | 22.338 | 670 | 0.867 | 26 | first foot leaves d1; "to mate." appears |
| 2 | 23.196 | 696 | 1.733 | 52 | foot lands on d2 |
| 3 | 24.054 | 722 | 2.600 | 78 | foot lands on d3 |
| 4 | 24.924 | 748 | 3.467 | 104 | foot lands on d4 |
| 5 | 25.770 | 773 | 4.300 | 129 | foot lands on d5 |
| 6 | 26.628 | 799 | 5.167 | 155 | foot lands on d6 |
| 7 | 27.486 | 825 | 6.033 | 181 | foot lands on d7 |
| 8 | 28.352 | 851 | 6.900 | 207 | foot lands on d8 = 17.Rd8# |
| 9 | 29.202 | 876 | 7.733 | 232 | he sits on d8; "mate." appears |
| 11 | 30.918 | 928 | 9.467 | 284 | slot is over: back to the 2D board |

To drop it in: a 1080x1920, 30 fps clip of 284 frames without type, its upper 22 % (422 px) dark. Set `INSERT_CLIP` in plan.py to its path, then
`render.py --part b`, `render.py --part join`, `sound.py finals`, `check.py final`. Parts a and c (build/edits/road-to-mate/part_a.mp4, part_c.mp4) stay as they are.
A shorter clip holds its last frame, a longer one is cut. `STEP1` is the pulse of the first step (it moves the step sounds), `SIT` the pulse on which he sits.

## Claims
The sites (Wikipedia, chesshistory.com, chess.com) could not be opened from the build machine; they were read only as web search results and summaries.
- "paris, 1858. / a box at the opera.", "a duke and a count / against one man.": a consultation game in the Duke's box during a performance
  (https://en.wikipedia.org/wiki/Opera_Game , https://en.chessbase.com/post/edward-winter-s-che-explorations-46- , https://www.chesshistory.com/winter/extra/morphy.html).
  Which opera was playing, and the exact date, are disputed, so the film names neither.
- Checked by check.py: "she won't walk out." / "she never walked out." (16.Qb8+ Nxb8), "a knight for two pawns" (10.Nxb5 cxb5 11.Bxb5+), "a rook for a knight" (13.Rxd7 Rxd7; two moves later 15.Bxd7+ Nxd7 also swaps his bishop for a rook), "every piece he had left was in the game" (after 14.Rd1: Qb3, Bb5, Bg5, Rd1),
  "mate. in 17 moves." (17.Rd8#), "a knight. a rook. the queen." (the three sacrifices, 10.Nxb5, 13.Rxd7, 16.Qb8+).
- Moves: `edits/games/morphy-opera-1858.pgn`, equal to the score typed into check.py; the search results show the same moves 12-17 (chess.com blog, lichess study).

The film starts after 7...Qe7 (19 plies are shown without a gap): one move a beat from move 1 would put the drop at more than 35 s.
Every move on the board was played; nothing had to be marked "not played". The queen dissolves just before the knight that takes her lands on b8; that is a picture, the capture is the real 16...Nxb8.
Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
