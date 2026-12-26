# king-hunt-2017

Bai Jinshi - Ding Liren, Chinese Team Championship 2017, 16.Rxd8 to the resignation after 32...Ne5+. 29.1 s. Made after `king-hunt-2015` (same look and code; other game, lines and song).

- The film starts with the white rook in the air; it takes the queen on d8 0.13 s after the start. Every ply to 26...Kg7 is shown; then 27.Bf4 Bf5 28.Bh6+ Kh7 29.Qxb7 Rxf2 30.Bg5 Rh8 are left out
  (card "four moves later"; the white king stays on h5 in them); then 31.Nxf7 to 32...Ne5+. Nothing is shown on the board that was not played.
- Red squares: every square the white king stood on, e1 to g4 (h5 to g4 is his last step).
- Song: Night Dancer (slowed), one uncut stretch, 25.58 to 54.71 s, one constant gain, up to the end of the file: "white resigned." on the last first beat of a bar (52.875 s), one more stroke at 54.06 s, then the recording dies away.
- A beat is 0.59 s. Quick replies are one beat apart; `plan.FRAME` puts them on frames so that no two landings are closer than 0.6 s (at most 23 ms off the beat table, 29 ms off a measured onset).

    plan.py   the film as data      beats.py   measures the beats      board.py draw.py film.py render.py   picture      sound.py   sound
    check.py  moves, claims, beats, captions; "final": also the finished files

    mkdir -p build/edits/king-hunt-2017; ln -sfn ../queen-for-king/sprites build/edits/king-hunt-2017/sprites
    .venv/bin/python edits/king-hunt-2017/check.py
    .venv/bin/python edits/king-hunt-2017/render.py --workers 1
    .venv/bin/python edits/king-hunt-2017/sound.py finals
    .venv/bin/python edits/king-hunt-2017/check.py final

## Claims

| line | source |
|---|---|
| moves, date 2017.11.04, China, 0-1 | lichess masters database, https://explorer.lichess.ovh/masters/pgn/cw97hcqa; equal to a copy typed from memory beforehand (check.py). It gives no city |
| "ding liren, 25" | born 24 October 1992 (search summary of Wikipedia, page not opened); computed in check.py |
| "he let white take his queen." | 15...dxc3 opened the d-file, 16.Rxd8 |
| "a knight jumps in." | 18...Na4 (attacks the queen), 19...Nc3+ |
| "no check this time. he offers a rook too.", "if white takes it, his queen falls." | 21.exd4 Nxd4+ 22.Ke3 (the only move) Nxc2+; also in a search summary of ChessBase |
| "the same trap again." | 23...Rd2: 24.Qxd2 Ne4+ and both king moves lose the queen to 25...Nxd2 or Bxd2 |
| "the king can only go forward." | both legal moves after 24...Ne4+ and the one after 25...Be7+ go to a higher rank |
| "one square left." | 26.Kxh5 is the only legal move |
| "six king moves. seven checks." | counted by check.py from 16.Rxd8 to 32...Ne5+ (skipped moves included) |
| "two ways out. both end in mate." | 32...Ne5+ has two legal answers; Stockfish: 33.Kh4 mate in 2, 33.Nxe5 mate in 3 |
| "20...Rd4!", "26...Kg7!" | Stockfish: both keep a winning position and are close to its first choice (20...h5 or 20...Rd6, 26...Rxf2). ChessBase singles out 20...Rd4; for 26...Kg7 the mark is ours |
| "white resigned." | 0-1 with no mate on the board; a search summary also says he resigned after 32...Ne5+ |

The queen sacrifice did not win by force: 17.Rd2 instead of 17.Ke2 was about equal (Stockfish). The film does not claim more.
