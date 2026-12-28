# queen-for-king

Letelier - Fischer, Leipzig 1960 (all 46 plies) as a black-and-white film with very large type. Song: Stress Relief (sped up),
beats 88-208 (34.236-80.836 s), one constant gain, the picture loops and the last phrase has the chords of the first. 46.6 s.

    plan.py      beat grid, landings, when each picture is on, the game from the PGN
    shots.py     the four 3D pictures (king under the blackboard, queen at the white house, queen portrait, last scene): geometry, light, camera
    photo.py     renders them with Mitsuba (environment of edits/photo_set) and makes the board sprites; every 4th frame of the last scene, the rest of it is optical flow
    draw.py      numba kernels, tight type (also on walls seen in perspective), pieces with contour / keyline and shadows
    board.py     the flat board seen from Black's side, moves, captures, and the line that was not played on the blackboard
    chalk.py     chalk diagram (the negative of our own board) and the real moves in our own handwriting
    film.py      exposure, tone curve, grain, dust, scratches, gate weave
    render.py    captions, giants behind the board, camera events (EVENTS), dives, scenes: --beats 88,101.. | --draft | full, --workers N
    sound.py     song + piece, chalk and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, mate line (Stockfish), captions; "final" also checks the finished files
    build.sh     everything in order

Between beats 126 and 166 the camera leaves the whole board six times, always arriving with a landing: with the minor pieces, 12...Qc7
("his queen waited."), 15...exf3 on the first beat of the chorus, 19.Kf2 Rxe6, 21...Rxe3 and, harder, 22...Rxe3. It is back within 1.8 s each time.

Every dive goes into a black piece and comes out of the same piece in the next picture. Red is kept for "hate", "his queen", "mate." and the
square f4; the last scene is the only one in colour.

The words are a short poem in the past tense; "he", "his" and "her" always mean Fischer and his queen, and the prices are the real captures:
"i hate chess." (interview on his flight to Iceland, March 2005) / 45 years earlier he was 17 and loved it / his mother stood for hours at the white
house so he could play (Regina Fischer's protest, autumn 1960, for the team trip to the Leipzig Olympiad) / he gave away a pawn (7...c5) / his queen said
nothing / white came like a storm, he walked into it / the white king had no home / a rook for a bishop (21...Rxe3) / a rook for a rook (22...Rxe3) / his queen for a pawn (23...Qxf4+) /
white resigned, the storm was over / if white touches her: mate (24.Kxf4 Bh6, marked "not played") / his last words (marked "as reported": the
wording differs between reports).

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
