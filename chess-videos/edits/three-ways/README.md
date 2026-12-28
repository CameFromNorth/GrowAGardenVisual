# three-ways

Levitsky - Marshall, Breslau 1912, 23...Qg3: a "!!" edit, 18.6 s. The queen can be taken three ways; each one is played out as a line marked "not played"; then the real end: White resigned.

    plan.py      the film as data: stretch of the song, moves and their beats, words, colours
    evals.py     Stockfish 17, depth 26, on every position shown -> evals.json (the bar and its number)
    render.py    pictures (flat board from Black's side), 2 processes; "still -9,0.3,4.5" writes stills at these beats
    sound.py     song + piece sounds, writes edits/private/three-ways.mp4, edits/out/three-ways_sfx.mp4, _silent.mp4
    check.py     moves, claims, timing; "final" checks the finished files too

Rebuild: `cd edits/three-ways; ../../.venv/bin/python evals.py; ... render.py; ... sound.py; ... check.py final`.
Pieces: our own Staunton set as baked for edits/merry-chessmas (`bake.py pieces`): copy its `cold_*` and `foot_*` files to build/edits/three-ways/sprites.
Font: Inter Tight, SIL OFL 1.1, `fonts/OFL-InterTight.txt`. The "!!" badge is drawn in render.py.

Song: all-the-stars.mp3, 173.590-192.223 s, uncut, one gain. 96.6 bpm (0.6211 s a beat). The bass stops at 176.8 s and comes back at 179.21 s: that is 23...Qg3.

Claims
- Moves: edits/games/levitsky-marshall-1912.pgn, all 46 plies identical to https://lichess.org/study/rsX6HnP7/y1bHLBmc, which also gives "White Resigns".
  Date, place and players: https://en.wikipedia.org/wiki/Levitsky_versus_Marshall and https://chesshistory.com/winter/extra/marshall1.html (seen through a web search only).
- Three captures on g3, mate, mate, a knight down: check.py (python-chess, Stockfish).
- The bar is honest: Black was already winning before 23...Qg3 (-5.3, then -5.4), so it hardly moves there; it falls to the end in the two mates.
- "Breslau, 1912": played on 20 July 1912 according to Winter's page (tournament book). The gold coins are a disputed story and are not in the film.
