# snow-king

Ed. Lasker - Thomas, City of London Chess Club, 1912 (all 35 plies, real mate) as the story of a snow king who is pulled down to the fire: every check costs him
exactly one rank, the thermometer rises from -30 to +9 degrees. All moves on a flat board from above; only three short stretches are 3D: the puddle (1.7 s),
the queen's coronet jumping down the steps (1.1 s), the king melting by the fire (4.7 s), which ends in the first picture.

Song: music_in/audio-6b2e3f.mp3, 4.70 to 49.70 s, uncut, one constant gain. The drop is at 15.04 s (8...O-O), from 18.51 on a kick every 1.7655 s:
11.Qxh7+ and then one ply a kick, mate on 43.23, where the song is low-passed. Plies 1 to 16 every .529 s. All clocks run in seconds of the song.

| file | song | first picture |
|---|---|---|
| snow-king | 4.70 - 49.70 | the puddle, "who melted / the king?" |
| snow-king-b | 4.70 - 49.70 | he stands by the fire, "he should have / stayed in the cold." |
| snow-king-short | 17.63 - 49.70 | the board, "she gave herself / to bring him down." |

    plan.py      song grid, game, words, degrees, 3D stretches, versions
    flat.py      the board: squares, photo pieces (sprites of edits/queen-for-king), camera, light from cold to warm, snow, sparks
    hat.py       his top hat as one picture with alpha
    state.py, world.py, bake.py, render.py     the 3D scene (Blender as bpy; meshes and venv of edits/two-queens)
    warp.py      pictures between the rendered ones, from their distance
    comp.py      air, snow, fire, words over the 3D pictures; puts the film together: preview|final a|b|short i/n
    sound.py     song, snow and the coronet far behind it; check.py: moves, claims, files; build.sh: everything in order

Claims: every one of his moves after 11.Qxh7+ is exactly one rank further down (check.py); he had to take the queen (only legal move).
Date: secondary sources only; some books give 18.O-O-O mate. Font: Caudex (Hjort Nidudsson), SIL OFL 1.1, `fonts/OFL-Caudex.txt`.
The versions with the song are never committed.
