# king-hunt-2015

Wei Yi - Lazaro Bruzon Batista, Danzhou 2015, 22.Rxf7 to the resignation after 36.Be1. 31 s. Made after `king-hunt-2007-b` (same look and code; other game, lines and song).

- The film starts with the rook in the air; it lands on f7 0.13 s after the start. Every ply to 30...Kg4 is shown; then 31.Qd3 Bxg2+ 32.Kxg2 Qa8+ 33.Kg1 Bg5 are left out
  (card "three moves later"; the black king stays on g4 in them); then 34.Qe2+ to 36.Be1. 36...e4 37.Qg2# is marked "not played"; the board goes back to the final position for "black resigned."
- Red squares: every square the black king stood on, g8 to h3.
- The last frames fly back to f7, the close-up of the first frame.
- Song: Space Song (sped up), one uncut stretch, 158.97 to 189.94 s, one constant gain. The song's own end is a fade of about 25 s, so the film ends with the second chorus: last sung word at 186.0 s,
  last deep bass stroke at 186.46 s ("black resigned."), word and chord ring on, the film stops just before the instrumental part begins (190.15 s).

    plan.py   the film as data      beats.py   measures the beats      board.py draw.py film.py render.py   picture      sound.py   sound
    check.py  moves, claims, beats, captions; "final": also the finished files

    mkdir -p build/edits/king-hunt-2015; ln -sfn ../queen-for-king/sprites build/edits/king-hunt-2015/sprites
    .venv/bin/python edits/king-hunt-2015/check.py
    .venv/bin/python edits/king-hunt-2015/render.py --workers 1
    .venv/bin/python edits/king-hunt-2015/sound.py finals
    .venv/bin/python edits/king-hunt-2015/check.py final

## Claims

| line | source |
|---|---|
| moves, date 2015.07.03, Danzhou, 1-0 | lichess masters database, https://explorer.lichess.ovh/masters/pgn/OE3uwO3o; equal to a second copy typed from memory beforehand (check.py) |
| "wei yi, 16" | born 2 June 1999 (search summaries of Wikipedia and chess.com, pages not opened); computed in check.py |
| "he gave a rook", "then he gave a bishop" | 22.Rxf7 Kxf7 (the rook took a pawn), 25.Be4+ Kxe4 |
| "no check this time", "quiet again. it threatens mate." | 26.Qf7 and 29.Qb3 are no check and no capture; if Black passes after 29.Qb3, 30.Qd3 is mate |
| "one square left" | 28...Ke4 is the only legal move |
| "his king is on the wrong side" | g4 and h4 are in White's half |
| "eight checks. ten king moves." | counted by check.py from 22.Rxf7 to 35...Kh3 (skipped moves included) |
| "whatever black plays, it is mate", "the best defence lasts 6 moves" | Stockfish: a forced mate after each of the 40 legal answers to 36.Be1, mate in 6 against the best |
| "26.Qf7!", "36.Be1!" | Stockfish: +6.6 and mate in 6. No "!!": 26.c4 also wins, by force (mate in 9) |
| "black resigned." | read from the score: 1-0, no mate on the board, Black to move. No page was found that says the word |
