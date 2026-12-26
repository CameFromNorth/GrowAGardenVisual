# bishop-g7-1983

Garry Kasparov - Lajos Portisch, Niksic 1983, 21.Bxg7 to the resignation after 35.Qb3+. 30.5 s. Same look and code as `king-hunt-2015` (other game, lines and song).

- The film starts with the bishop in the air; it lands on g7 0.13 s after the start. Shown: 21.Bxg7 to 26.Rxd7 and 30...Ne5 to 35.Qb3+ (21 plies).
  Not shown: 26...Qc5 27.Qh7 Rc7 28.Qh8+ Kf7 29.Rd3 Nc4 30.Rfd1 (8 plies; card "four moves later"). Every move on the board was played; there is no side line.
- Red squares: every square the black king stood on, g8 to f3 (f7 lights up with the cut: 28...Kf7 is one of the moves left out).
- The last frames fly back to g7, the close-up of the first frame.
- Song: I Will Survive, one uncut stretch, 119.774 to 150.274 s, one constant gain. The band plays its last stroke at 145.48 s and stops; the voice comes in alone at 146.95 s ("black resigned."),
  holds one word for three seconds and lets go at 150.0 s. The film ends in the breath before the next line (150.45 s).

    plan.py   the film as data      beats.py   measures the beats      board.py draw.py film.py render.py   picture      sound.py   sound
    check.py  moves, claims, beats, captions; "final": also the finished files

    mkdir -p build/edits/bishop-g7-1983; ln -sfn ../queen-for-king/sprites build/edits/bishop-g7-1983/sprites
    .venv/bin/python edits/bishop-g7-1983/check.py
    .venv/bin/python edits/bishop-g7-1983/render.py --workers 1
    .venv/bin/python edits/bishop-g7-1983/sound.py finals
    .venv/bin/python edits/bishop-g7-1983/check.py final

## Claims

| line | source |
|---|---|
| moves, Niksic 1983, 1-0 | lichess masters database, https://explorer.lichess.ovh/masters/pgn/evHMrIjP (date there: 1983.??.??); moves 21 to 35 equal to a second copy typed from memory beforehand (check.py) |
| "garry kasparov, 20" | born 13 April 1963 (search summaries of Wikipedia and others, pages not opened; encyclopedia.com alone says 12 April); tournament late August to 12 September 1983 (search summaries of olimpbase and The Spectator, not opened) |
| "he gave a bishop for one pawn" | 21.Bxg7 took a pawn, 21...Kxg7 the bishop |
| "no check. no capture.", "22.Ne5!" | board; Stockfish depth 22: Ne5 +1.8, the next best move (Rf5) +0.9 |
| "one threat: mate on f7." | if Black passes after 24.Qf5, 25.Qxf7 is mate and the only mate in one |
| "then he gave a knight and took a rook" | 25.Nd7+ Rxd7 26.Rxd7 |
| "four moves later" | eight plies left out |
| "now black makes a mistake" | 30...Ne5: Stockfish +3.3 before, +8.5 after |
| "now every white move is a check" | 31 to 35, all five |
| "even a pawn gives check" | 33.g4+, the pawn itself |
| "into white's camp" | f4 and f3 are in White's half |
| "every answer leads to mate" | 35...Ke2 36.Qe3#, 35...Nd3 36.Qxd3#, 35...Qc3 mate in 3 |
| "black resigned." | read from the score: 1-0, no mate on the board, Black to move. No page was found that says the word |
