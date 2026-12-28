# glass-heart

Zukertort - Anderssen, Breslau 1865 (all 23 plies) in glass. The black king is a hollow vessel with a heart in it; it beats on the beat of the song (79.4 bpm, one move
a heartbeat), twice as fast from 8...Kxf7 on. 11.Qg5+ sits on the break of the song, 11...hxg5 (the queen shatters) on the last entry of the hook, 12.Bxg5 mate on the
sub bass; then the heart stops, the monitor line stays flat and a crack runs through the king.
Owner's rule (25 December): the chessboard is always two-dimensional, straight from above; the 3D glass is only an insert.
Four films from the same material (plan.FILMS), each on one uncut stretch of music_in/can-you-feel-my-heart-sped-up.mp3 at one constant gain:

    glass-heart            30.0 s, song from 129.740 s, "his heart stops / in 12 moves."      glass-heart-b        the same with "why did she / break?" first
    glass-heart-short      16.4 s, song from 143.340 s, "his heart stops / in two moves."     glass-heart-short-b  the same with "why did she / break?" first

    plan.py      beat grid, landings, films and words, shots, cameras (shared by Blender and the compositor), clock of the splinters
    flat.py      the chessboard: squares, photo pieces, the king's small beating heart, red light on the beat, pulse line, framing
    pieces.py    pieces of the flat board from edits/photo_set (never with one thread: its renderer then waits for ever)
    world.py     Blender/Cycles for the inserts: glass, lights in light groups, heart, crack          sim.py   splinters
    film.py      renders the inserts as layers; every finished picture is skipped                      job.sh   one render job in the background, starts again after a memory kill
    look.py      exr -> denoised light groups -> small files, film curve, glow
    comp.py      light over time, inserts, words, grain:  at <width> <beats>
    make.py      final | preview: puts the four films together in pieces of 60 frames
    sound.py     song + glass, heart and crack sounds:  preview | finals
    check.py     moves, mate, captures, flight squares, the claims of the words, king and moving piece in the picture; "final" also the finished files

Order: pieces.py (.venv), job.sh all, finals.sh; the others run in build/edits/glass-heart/venv.

Environment: python3 -m venv build/edits/glass-heart/venv, then the bpy 5.3.1 wheel, pyoidn 2.5.1.0, OpenEXR, zstandard, scipy, scikit-image, opencv-python-headless, skia-python, chess.
Meshes: edits/photo_set/solids.py (its king at 300, the other pieces rebuilt at 190 cells a square into build/edits/glass-heart/mesh).
Font: Instrument Serif, SIL OFL 1.1, `fonts/OFL-InstrumentSerif.txt`. Everything else was made for this film.
