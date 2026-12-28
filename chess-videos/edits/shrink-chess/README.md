# shrink-chess

"what if the board shrinks every 5 moves?" Our own rule twist, played out in one real game by a search program: 26.3 s, 1080x1920, a flat board of charred wood whose outer ring cracks, glows
and falls into the pit three times.

## The rules
1. Normal chess, but after every 5 moves by each side the outer ring of what is left of the board burns away with everything on it: 8x8, 6x6, 4x4, 2x2. Burnt squares do not exist any more.
2. A king that stands on the burning ring loses (both kings: draw).

Fine print: mate and stalemate count before the ring burns. A pawn promotes only on ranks 1 and 8, so after the first ring no pawn can become a queen; one that stands at the edge just stands.
Castling is left out of the simulator (it puts the king on the ring that burns first). Two kings can never both stand on the last 2x2, so the game is over after move 15 at the latest.

## The game
    1.e4 e5 2.Ke2 Ke7 3.d4 d5 4.Nf3 Nc6 5.Qd3 Qd6 (ring 1: 14 pieces) 6.Ke3 exd4+ 7.Nxd4 Ne5 8.f4 Kf6 9.fxe5+ Qxe5 10.Nf3 dxe4 (ring 2: 7 pawns)
    11.Qxe4 Qf5 12.Qc6+ Qe6+ 13.Kd4 Qxc6 14.Ne5 Qe6 15.Ke4 Qxe5+ (ring 3: the black king on f6)   1-0

`search.cpp` played it against itself, both sides with the full search, no scripted blunder; only 1.e4 e5 2.Ke2 Ke7 were given, and the game was picked from several hundred.
When a side is lost by force the program prefers the move that wins most wood, which is why Black eats everything at the end.
Solved to the end by the same program: after move 10 White wins by force and never lets go; 13.Kd4 (leaving the queen) wins, taking on e6 wins too; 13...Qxc6 is not the losing move, Black is lost already.
So no line on screen calls it a blunder. "The bongcloud" is the nickname of 1.e4 e5 2.Ke2; "theory" is a joke: every king has to leave its first rank within five moves here.

## Files
    sim.py       the referee: the rules in plain Python        search.cpp   move generator, alpha-beta, self-play, story filter ("play", "eval")
    plan.py      song grid, moves, landings, lines, camera     render.py    picture (--stills beats | --range f0,f1 | full)
    sound.py     song + quiet effects, writes the finals       check.py     rules against python-chess, every line on screen, "final" = the finished files
    build.sh     everything in order; sprites from edits/queen-for-king, sprite loader (draw.py) from edits/fischer-13

Song: discord-remix-eurobeat-brony.mp3, one uncut stretch from 93.843 s to 120.143 s, one constant gain, 210 bpm, one move every two beats (0.571 s).
Ring 1 on the return of the full band after its break (100.7 s of the song), ring 2 on a new bar (108.7 s), ring 3 after a stop of two beats (117.9 s).

Font: League Gothic (The League of Moveable Type), SIL OFL 1.1, `fonts/OFL-LeagueGothic.txt`.
