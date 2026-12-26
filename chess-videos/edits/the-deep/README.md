# the-deep

Ed. Lasker - Thomas, London 1912 (all 35 plies, real mate): the board is a sunken staircase, every rank one real step deeper. Every check pulls the
black king exactly one rank down, from the sun under the surface to the floor of the sea, where the queen who gave herself already lies.

Song: music_in/audio-6b2e3f.mp3, whole, one constant gain. Muffled to 15.04 s (kicks at 1.252 + 1.7167 n, 139.8 bpm), then open, kicks at
18.51 + 1.7655 n (135.9 bpm), low-passed from 43.2 s. 11.Qxh7+ on 18.51, then one ply a kick, mate on 43.23. Plies 1 to 20 every .74 to .87 s.

Three versions of the same material (`plan.py`, VERSIONS), the song always one uncut stretch:

| file | song from - to | first picture |
|---|---|---|
| the-deep | 0.00 - 50.50 | the mated king, "how did he get / down here?" |
| the-deep-b | 0.00 - 50.50 | the fallen queen, "she sank first. / why?" (first 3 s differ) |
| the-deep-short | 17.63 - 49.43 | the queen about to go to h7, "she gave herself / to pull him under." |

    plan.py      song grid, landings, the game, words, depths, versions
    state.py     where everything is at second t: pieces, lamp, light, camera (numbers only)
    world.py     Blender 5.3 as `bpy`: stairs, ruin, coral, sea floor, marble and bronze; pieces are our own Staunton set (edits/two-queens/meshes.sh)
    bake.py      the patterns, once: on the vertices of the pieces, the unrolled stairs as pictures
    render.py    every second frame as solid things and light, with distance and masks (Cycles, resumable, equal frames only once)
    warp.py      exact pictures for any moment between them, from distance and camera; motion blur; a slow camera drift in the opening
    comp.py      the water: haze, sun shafts, caustics, lamp glow, living light, snow, bubbles, pressure waves, words, finish (resumable pieces)
    sound.py     song, stone and water far behind it; check.py: moves, claims, beats, files
    build.sh     everything in order (about 3 h on 3 cores)

Depths on screen are our own numbers; 200 m (the last sunlight) and 10 935 m (the deepest place) are real. Font: Marcellus (Astigmatic), SIL OFL 1.1,
`fonts/OFL-Marcellus.txt`. The versions with the song are never committed.
