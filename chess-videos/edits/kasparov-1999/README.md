# kasparov-1999

Garry Kasparov - Veselin Topalov, Hoogovens, Wijk aan Zee, 20 January 1999, 1-0: from 24.Rxd4 to 44.Qa7, all 41 plies. Same family as `edits/queen-for-king` (black-and-white photo pieces,
very large type) with its own idea: a white room that turns red. Every square the black king has touched turns red, and with each of his nine steps from a7 to e1 a red sheet comes
one step further down the wall. At the end the camera rises over a real board and shows the whole way.
Song: The Perfect Girl, one uncut stretch 67.007-107.940 s, one constant gain, 40.9 s.

    plan.py      beat grid, landings, cuts, the game from the PGN, the king's way; writes game.json for the 3D board
    shots.py     3D pictures: Hook (two rooks, the king), End (the fall, the way); photo.py renders them with mattes (Mitsuba, needs PHOTO_THREADS >= 2)
    board.py     flat board: red squares, red wall (edge), low sun, moves          draw.py, film.py   type, pieces, film look
    render.py    type (CAPS), camera (EVENTS), scenes: --beats 2,18.5 | --draft | --range f0,f1 | --plates low
    sound.py     song + piece and air sounds; "draft", "finals"        check.py   moves, claims, reading times; "final"
    build.sh     everything in order; needs the meshes and sprites of edits/queen-for-king and the light meshes of edits/money-carlsen

Song, measured: beat 0.46504 s (129.02 bpm). 67.037 s first beat of the film; 74.48 s the bass goes away (26...Kxa5, the king runs); 81.918 s it is back (31...Kxa3);
89.36 s loudest bar of the stretch (36.Bf1); 101.45 s the king falls.

Score: identical in the Lichess masters database (9gFZXLl5) and in Caissabase (text compared); PGN in edits/games/kasparov-topalov-1999.pgn.

Claims
- "kasparov gave away a rook": 24.Rxd4 cxd4, for a pawn. "then offered another": 25.Re7+, which 25...Qxe7 could take. "topalov took the first": he did not have to; 24...Kb6 was better
  (Stockfish; also https://en.wikipedia.org/wiki/Kasparov%27s_Immortal, read as a search extract).
- "it ran across the whole board": a7 b6 a5 a4 a3 b4 c3 d2 d1 e1, from White's seventh rank to White's first.
- "then one quiet move": 36.Bf1, no check and no capture; it attacks the queen on c4.
- "the queen fell, then the rook": 38.Bxc4 and 39.Qxh8.
- "topalov resigned": after 44.Qa7. No forced mate exists there, so none is shown.
- "the king never came home": it stood on e1 at the end.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
