# immortal-walk

Adolf Anderssen - Lionel Kieseritzky, London 1851, the "Immortal Game", as a walk: the white queen crosses a board that opens into space while her shell breaks off;
then the real game from 10.g4 (24 plies, one a beat, no gap) on the flat board; then her last three steps, 22.Qf6+, the knight takes her, her light goes into the bishop on d6
and 23.Be7 is mate. 47.0 s, 1410 frames. The idea (a walk towards one's destiny) follows a well-known edit of a film series; nothing of it is used: no pictures, sound, words, names or costumes.
Song: Snowman, one uncut stretch 40.970 - 87.970 s at one constant gain. It starts on the first beat of the first chorus and ends after the last hit of that chorus (87.35 s) has died away;
the next verse begins at 88.00 s. Kick on the even beats, clap on the odd ones, 0.85813 s a beat. Two kicks (beats 8 and 42) are played about 75 ms early; her 8th step and 22...Nxf6 go with them.

    plan.py      the film as data: song, landings, shots, lines, lit squares
    beats.py     measures the beats in the song
    bishop.py, sprites.py      this film's bishop (slim mitre, fine cut) for the 3D shots and for the flat board
    space.py     the space round the board (computed)
    world.py, shots.py         the 3D scenes as functions of the beat;   job.sh  renders what is missing
    grade.py     space, stars, sparks, bloom, film curve, words over the 3D pictures
    flat.py, board.py, draw.py, film.py      the flat board
    render.py    the whole film;   sound.py  song + quiet piece sounds;   check.py  checks;   build.sh  everything in order

## Claims and sources
Checked by check.py with python-chess: the moves (the PGN equals a score typed in separately), "a bishop. a rook. the other rook. the queen." = every white piece that was taken
(11...cxb5, 18...Bxg1, 19...Qxa1+, 22...Nxf6; two pawns fell too), "mate." (23.Be7#, the bishop alone gives check), the pieces of the 3D pictures on their true squares.
"london, 1851. the immortal game.": an offhand game during the London tournament of 1851; the name was given by Ernst Falkbeer in 1855
(https://en.wikipedia.org/wiki/Immortal_Game , https://en.chessbase.com/post/50-games-anderssen-kieseritzky-the-immortal-game ; read only as a web search summary).
**Were the last moves played?** Sources do not agree: some say that Kieseritzky resigned around move 20 and that the finish was only announced or added in print.
The film shows the score as it is always printed, to 23.Be7#, and makes no claim about this on screen.
"!!" at 18.Bd6 is the traditional mark of the move (our own drawing). Stockfish (depth 20) gives +3.0 for it and prefers 18.Re1 (+3.3); 18...Qxa1+ would have held (0.0). The film claims nothing about this.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
