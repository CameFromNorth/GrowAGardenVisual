# second-queen-2013

Viswanathan Anand - Magnus Carlsen, World Championship 2013, Chennai, game 9 (21 November 2013): 20...axb4 to the resignation after 28...Qe1. 29 s. Look and code of `king-hunt-2015`.

- The film starts with the a-pawn in the air; it takes on b4 0.24 s after the start. That pawn walks b3, b2 and queens on b1. All 17 plies from there to the end of the game are shown.
- One block "not played" (4 landings of 21, 4.3 s), before White's mistake: 28.Bf1 Qd1 29.Rh4 Qh5. Then the board goes back and 28.Nf1 is played.
- Red squares: the walk of the pawn (b4 to b1); g7 while the knight guards it; h4 and h7, where White wants to mate; at the end the diagonal e1-h4, which the knight opened by leaving g3.
- The last frames fly back to b4, the close-up of the first frame.
- Song: After Dark, one uncut stretch, 222.660 to 251.693 s, one constant gain: the last 29 s of the song with its real end. Last bass drum at 248.61 s ("white resigned."),
  last stroke at 249.47 s (the king hits the board), then the last chord dies away in the recording.
- One step of plan.py is two beats of the song (0.857 s): the loud strokes (bass drum with hat, or snare) come on every second beat, and every piece lands on one of them.

      plan.py   the film as data      beats.py   measures the strokes      board.py draw.py film.py render.py   picture      sound.py   sound
      check.py  moves, claims, beats, captions; "final": also the finished files

      mkdir -p build/edits/second-queen-2013; ln -sfn ../queen-for-king/sprites build/edits/second-queen-2013/sprites
      .venv/bin/python edits/second-queen-2013/check.py
      .venv/bin/python edits/second-queen-2013/render.py --workers 1
      .venv/bin/python edits/second-queen-2013/sound.py finals
      .venv/bin/python edits/second-queen-2013/check.py final

## Claims

| line | source |
|---|---|
| moves, date 2013.11.21, Chennai, round 9, 0-1 | lichess masters database, https://explorer.lichess.ovh/masters/pgn/MXF8wCPS. The moves from 22...b3 on equal the list in the task, but for 24...g6 (the task had g5) |
| "magnus carlsen, 22" | born 30 November 1990 (search summaries of Wikipedia and IMDb, pages not opened); computed in check.py |
| "three more steps", "two steps left.", "one step left." | the pawn on b4, b3, b2; it queens on b1 |
| "but white wants mate first.", "one knight guards g7." | after 26.Qh6 only the knight on e8 (and the king) covers g7; without it 27.Qg7 is mate |
| "black's king is boxed in." | from 24...g6 to the end the king can only go g8-h8 and back |
| "white: two moves from mate. black needs one." | after 27.Rf4: Rh4 and Qxh7 is mate if Black does nothing, no single move is; b2-b1 is one |
| "only 28.Bf1 holds.", "stockfish: about equal", "28.Nf1??" | four legal moves; Stockfish 17: 28.Bf1 about -0.1, 28.Kf2 -1.9 (depth 24) to -3.3 (depth 32), 28.Nf1 -3.7, 28.Rf1 -5.1. The Week in Chess gives 28.Bf1 as equal, lavichess.com says only 28.Bf1 holds, the reports call 28.Nf1 a blunder (search summaries, pages not opened) |
| "black must give the queen back." | after 29.Rh4 every move but 29...Qh5 is mated (Stockfish: in at most 3 for the next best); there 30.Nxh5 takes the new queen |
| "the knight left g3. the line to h4 is open." | e1-f2-g3-h4; after 28.Bf1 the knight on g3 would block it |
| "white's mate is gone." | 28...Qe1 covers h4: 29.Rh4 Qxh4. Stockfish: -3.9 for the best move |
| "white resigned." | the score ends 0-1 with White to move; reports say that Anand resigned after 28...Qe1 (search summaries) |

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
