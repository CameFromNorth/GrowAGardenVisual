# king-hunt-2007-b, the second cut

Same game, same code, other plan: 26 s instead of 43.7 s, made after the Instagram retention curve of the first cut (two thirds had left before the queen sacrifice; the king walk held;
nobody watched the recap and the end card).

- The film starts in the middle of 21...Qxf2+, from the position after 21.Bxf6; the queen lands 0.13 s after the start. The 41 plies before that are not shown. From there every ply of the game is
  shown in order to 28...Bc8, then the line 29.h3 Rh6+ 30.Qh5 Rexh5#, marked "not played", then the board goes back to the final position for "white resigned."
- No 3D inserts, no name card, no recap, no end card. Name, age and place are a small tag under the board. Nothing important lies below y = 1600.
- The last frames fly back to f2, the close-up of the first frame.
- Song: Let Down (sped up), one uncut stretch, 210.32 to 236.25 s, one constant gain. 21...Qxf2+ on beat 34 of the table (210.45 s, +10 dB in the bass), 28...Bc8 on beat 68 (226.87 s, +16 dB,
  the strongest blow), "white resigned." on beat 80 (232.76 s), the last blow of the band. The film ends 3.5 s later in the ringing last chord, about 9 dB down.

    plan_b.py    the cut as data          render_b.py, sound_b.py    render.py and sound.py with plan_b.py in the place of plan.py
    check_b.py   the checks of this cut; "final" also the finished files

    .venv/bin/python edits/king-hunt-2007/check_b.py
    .venv/bin/python edits/king-hunt-2007/render_b.py --workers 1
    .venv/bin/python edits/king-hunt-2007/sound_b.py finals
    .venv/bin/python edits/king-hunt-2007/check_b.py final

Claims: see README.md. New here: "one square left.": after 27...Rxe5+ the only legal move is 28.Kh4 (check_b.py). "why?" is answered on screen by the forced mate.
"white resigned." is read from the score (0-1, no mate on the board, White to move); no page was found that says the word.
