# bishop-h3-1998

29.2 s, 9:16. Veselin Topalov - Alexei Shirov, Linares 1998 (round 10, 4 March 1998), 0-1. Look and code of `edits/king-hunt-2007` (second cut): black-and-white photo pieces on a flat board, one red.

- The film starts in the middle of 47...Bh3 (position after 47.Kg1); the 93 plies before are not shown. Every ply from there to the last one, 53...Kb3, is shown in order.
  Then the line 54.Bc5 d3 55.Ke3 Kc2 56.Ba3 d2 57.Ke2 d1=Q+, marked "not played", then the final position for "white resigned." The last frames fly back to the first picture.
- Song: Another Love (sped up), one uncut stretch, 166.93 to 196.10 s, one constant gain. 47...Bh3 on the bass drum at 167.09 s, 53...Kb3 on the hardest bass drum of the stretch (184.03 s),
  "white resigned." on the band's last blow (192.91 s), 64 beats after 47...Bh3; the last chord then rings down for 3.2 s.

    plan.py    the film as data        render.py (words, options), render_core.py (camera, light), board.py, draw.py, film.py
    beats.py   how the beats were measured        sound.py    the mix        check.py    all checks; "final" also the finished files

    .venv/bin/python edits/bishop-h3-1998/check.py
    .venv/bin/python edits/bishop-h3-1998/render.py --workers 1
    .venv/bin/python edits/bishop-h3-1998/sound.py finals
    .venv/bin/python edits/bishop-h3-1998/check.py final

Needs build/edits/bishop-h3-1998/sprites -> ../queen-for-king/sprites.

## Claims
- Moves, result, date, place: lichess masters database, game jGpqLI0o. The score ends 53...Kb3 0-1 with no mate on the board, so "white resigned." is read from the score.
- "his last piece": before 47...Bh3 Black has king, bishop and four pawns; 48.gxh3 takes the bishop (check.py).
- "taking it cost a move", "white's king came too late": 48.gxh3 is the move White needs for his king. After 47...Bg4 48.Kf2 Kf5 49.Ke3 he stands on e3 and Stockfish gives only about -0.9; in the game
  49...Ke4 takes e3 away from him. White cannot avoid it by not taking: 48.Kf2 and 48.Kh2 lose too (Stockfish -6 to -7).
- "any other move throws it away": at 48...Kf5, 49...Ke4 and 50...d4 Stockfish 17 gives the played move about -6 and every other legal move 0.00 or worse for Black (check.py; depth 26 to 36). It is said of these moves, not of 47...Bh3.
- 47...Bh3 itself: Stockfish depth 43: -6.8, the next bishop moves -0.9 to -0.8. That is a strong hint that they only draw, not a proof, so the film does not say it.
- "it can only stop one": shown by the line; Stockfish gives every position of it as won for Black. The line is an example, not the best defence.
- The film does not call it one of the best moves ever. Search summaries (the pages are blocked here) say that Tim Krabbe's list "The 110 Most Fantastic Moves Ever Played" ranks it second (ChessBase article
  "Understanding before moving 198") and that Wikipedia calls it one of the greatest moves.

Fonts: Inter Tight, SIL Open Font License (fonts/OFL-InterTight.txt).
