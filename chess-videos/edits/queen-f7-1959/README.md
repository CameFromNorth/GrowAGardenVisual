# queen-f7-1959

Mikhail Tal - Vasily Smyslov, Candidates Tournament 1959, round 8 (Bled), 19.Qxf7 to the resignation after 26.Bd4. 30.9 s. Made after `king-hunt-2015` (same look and code; other game, lines and song).

- The film starts with the queen in the air; it lands on f7 0.14 s after the start. All 15 plies from there to the end of the game are shown.
- One line that was not played (4.5 s, labelled): why the rook could not take at once, 19...Rxf7 20.Rxd8+ Ng8 21.Nxf7#. Then the board goes back to the game.
- The last frames fly back to f7, the close-up of the first frame.
- Song: Can You Feel My Heart (sped up), one uncut stretch, 149.206 to 180.106 s, one constant gain. It starts at the hardest bass drum of the last section; the band stops
  at 176.53 s ("smyslov resigned.") and the last chord rings out: the real end of the song. The film stops 3.6 s after the last stroke, 17 dB down; the file rings on, ever quieter, for 3.8 s.
- The file music_in/can-you-feel-my-heart-sped-up.mp3 is AAC in an mp4 box: it is read with ffmpeg (plan.song), librosa cannot open it.

    plan.py   the film as data      beats.py   measures the beats      board.py draw.py film.py render.py   picture      sound.py   sound
    check.py  moves, claims, beats, captions; "final": also the finished files

    mkdir -p build/edits/queen-f7-1959; ln -sfn ../queen-for-king/sprites build/edits/queen-f7-1959/sprites
    .venv/bin/python edits/queen-f7-1959/check.py
    .venv/bin/python edits/queen-f7-1959/render.py --workers 1
    .venv/bin/python edits/queen-f7-1959/sound.py finals
    .venv/bin/python edits/queen-f7-1959/check.py final

## Claims

| line | source |
|---|---|
| moves, date 1959.09.18, round 8, 1-0 | lichess study, https://lichess.org/api/study/KJ5Vxrwu/ZzzKXjLn.pgn; equal to a second copy typed from memory beforehand (check.py). The game is not in the lichess masters database (its opening line has no games there) |
| "bled 1959" | rounds 1 to 14 were played in Bled (search summaries, pages not opened); the study's Site names all three cities |
| "mikhail tal, 22" | born 9 November 1936 (search summaries of Wikipedia and chess.com); computed in check.py |
| "former champion", "world champion 1957–58" | Smyslov won the title in April 1957 and lost it in the 1958 return match (search summaries of Wikipedia) |
| "he offered his queen" | the rook can take on f7 at once, and does so a move later |
| "take it and watch." "mate." "every defence is mate by move 22" | python-chess and Stockfish: after 19...Rxf7 20.Rxd8+ there are three legal answers: Ng8 21.Nxf7#, Rf8 and Ne8 are mate on move 22 |
| "white's king blocks his rook." | 20.Kd2 is the only legal move; Rd1 no longer attacks d8 |
| "a queen for a queen." "a rook for a knight." | captures from 20...Rxf7 on: Q, r, q, N |
| "the other knight joins in." "and takes a pawn." | the knight from f3: 23.Ne5+, 24.Nxc6 |
| "black checks. and checks again." "this time he blocks." | 24...Ne4+ 25.Ke3 Bb6+ 26.Bd4; the two checks before were answered with the king |
| "two black pieces attacked." | Ne4 by the king, Bb6 by the bishop. Not lost by force: 26...Nc5 covers both, Stockfish then +4 |
| "smyslov resigned." | the note to 26.Bd4 in the study: "here Smyslov decided to throw in the towel"; a search summary of another annotation agrees |

No "!!" on screen. (Stockfish: 19.Qxf7 +4, every other move about 0.)
