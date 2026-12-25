# glass-heart

Zukertort - Anderssen, Breslau 1865 (all 23 plies) in glass. The black king is a hollow vessel with a heart in it; it beats on the beat of the song (79.4 bpm, one move
a heartbeat), twice as fast from 8...Kxf7 on. 11.Qg5+ sits on the break of the song, 11...hxg5 (the queen shatters) on the last entry of the hook, 12.Bxg5 mate on the
sub bass; then the heart stops, the monitor line stays flat and a crack runs through the king.
Song: music_in/can-you-feel-my-heart-sped-up.mp3 from 129.740 s, 30.0 s in one piece at one constant gain, 900 frames. The last picture is the first one without the heart, so it loops.

    plan.py      beat grid, landings, words, shots, cameras (numpy, shared by Blender and the compositor), clock of the splinters
    world.py     Blender/Cycles: glass, board, lights in light groups (key, heart, hl, hlb, rim, edge, beamb, beamc, mate), heart, crack
    sim.py       splinters: Voronoi cells clipped by the skin of the piece, thrown, bouncing
    film.py      all 3D renders as layers (npz): stills | board (crops round the moving piece only) | break | views; every finished picture is skipped
    job.sh       one render job at the lowest priority, starts again after a memory kill:  job.sh board 14
    look.py      exr -> denoised light groups, film curve, glow
    comp.py      light over time, monitor line, mist from depth, 2D camera, words, grain:  at <width> <beats> | run <width> <step> <file> [from to]
    sound.py     song + glass, heart and crack sounds; "finals" writes edits/private and edits/out
    check.py     moves, mate, captures, flight squares, beats, king in the picture; "final" also the finished files

Why it is quick: with a still camera only the crop round the moving glass changes, so the board film needs about 250 small renders and one large one. Light groups are mixed
afterwards, so the heartbeat, the squares and the two bishops' light cost nothing to change.

Environment: python3 -m venv build/edits/glass-heart/venv, then the bpy 5.3.1 wheel, pyoidn 2.5.1.0, OpenEXR, scipy, scikit-image, opencv-python-headless, skia-python, chess.
Meshes: edits/photo_set/solids.py (its king at 300, the other pieces rebuilt at 190 cells a square into build/edits/glass-heart/mesh).
Font: Instrument Serif, SIL OFL 1.1, `fonts/OFL-InstrumentSerif.txt`. Everything else was made for this film.
