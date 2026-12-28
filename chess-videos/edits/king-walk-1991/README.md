# king-walk-1991

Nigel Short - Jan Timman, Tilburg 1991, from 31.Kh2 to the end: the white king walks g1-h2-g3-f4-g5 with both queens on the board. 28.6 s, 857 frames, 1080 x 1920, 30 fps.
Made in the form of `king-hunt-2007-b` (same board, pieces, type, camera and light); there the king was hunted, here he is the attacker.

- First frame: 31.Kh2 is in the air; it lands 0.37 s after the start. The 60 plies before it are not shown; the seven after it all are, in order.
- After 34.Kg5 two lines that were not played, on the smaller board with the label "not played": 34...Bxd7 (mate in two) and 34...Kh7 (mate in five, the longest any move lasts).
  Then the board goes back to the final position: "black resigned.", his king falls, and the camera flies back to h2.
- Song: High Hopes (sped up), one uncut stretch, 143.390 to 171.957 s, one constant gain: the real end of the song. 31.Kh2 on the first beat of a bar (143.756 s);
  34.Kg5 on the return of the bass drum after eight beats without it (151.755 s, the strongest onset of the stretch); "black resigned." on the last strong stroke (169.363 s);
  his king hits the board on the last chord (170.366 s), which rings out in the recording and is gone when the film ends.
- Beats: the grid is counted in eighths (0.333 s), the main beat is every odd one. All 21 landings are on odd beats, 2 to 12 apart, 0.65 s at the least. Beat 93 is skipped, no clear stroke was found there.

    plan.py      the film as data          beats.py    measures the beats
    render.py    board.py draw.py film.py  the picture: --beats 41,65 --name x | --draft | --workers N
    sound.py     song + quiet piece sounds; "finals" writes edits/private and edits/out
    check.py     moves, claims, beats, lines; "final" also the finished files

    .venv/bin/python edits/king-walk-1991/check.py
    .venv/bin/python edits/king-walk-1991/render.py --workers 1
    .venv/bin/python edits/king-walk-1991/sound.py finals
    .venv/bin/python edits/king-walk-1991/check.py final

Needs build/edits/king-walk-1991/sprites -> ../queen-for-king/sprites.

## Sources
- Game: lichess masters database, https://explorer.lichess.ovh/masters/pgn/DH1VpdPy, equal move for move to the lichess study https://lichess.org/study/35YXYVLY/rWCrhulf ,
  which ends "34. Kg5 { 1-0 Black resigns. }". The Spectator column of 2 November 1991 ("34 Kg5 Black resigns") was seen only as a web search summary.
  The day is given as 21 or 25 October in different places; the film names only the year.
- "his king left the castle": he castled on move 8 and 31.Kh2 is his first king move since. "left the castle" is a picture, not a chess term.
- "both queens are still on", "black attacks his rook" (33...Bc8 opens the bishop on d7), "he leaves it there": check.py.
- "he wants h6. then mate on g7.": the threat 35.Kh6 and 36.Qg7#: check.py.
- "18 ways to answer Kg5", "all of them end in mate", "mate in two", "mate in five": Stockfish finds a forced mate in at most five moves after each of the 18: check.py.
- "34.Kg5!": Stockfish: the only move with a forced mate (mate in 6; the next best about +7). ChessBase gives it "!!" (web search summary).
- The film does not say that Black was fine before the walk: he was already lost (+6 before 31.Kh2).

Font: Inter Tight, SIL OFL 1.1, `fonts/OFL-InterTight.txt`. The version with the song is never committed.
