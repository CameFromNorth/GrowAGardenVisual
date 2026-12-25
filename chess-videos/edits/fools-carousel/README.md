# fools-carousel

NN - Greco, about 1620 (all 26 plies, seen from Black's side): a smothered mate on a mechanical music box. One black knight wears a pleated ruff and a golden
bell, he is the fool. Black gives away his queen, White's own men lock their king in. 30.1 s, 902 pictures, all path traced. Song: Fools on Parade, the whole
song unchanged and once more from beat 48; it fades out by itself over its last four beats, there the house goes dark, and one lamp strikes on beat 48.

    plan.py      beat grid (beat k at 0.042 + 0.3335 k s), landings, the game from the PGN
    game.py      the moves as json for the renderer, whose environment has no python-chess
    assets.py    built once: lighter piece meshes, brass rings and crosses, ruff, bell, rim with ornament and bulbs, curtain with fringe, walnut and marble
    scene.py     where everything stands, all lamps and cameras for any beat (no renderer in it)
    photo.py     Mitsuba 3 scene and picture (environment of edits/photo_set): path tracing, denoised with albedo and normals; single pictures: --beats 37.3,39.8
    shoot.py     board: the opening has a fixed camera, so one whole picture and then only the region of every move | clean: the same regions without the moving man and
                 one sharp picture per frame (castling: 8 per frame), for the motion blur | above: the mate from above | free: everything else, picture by picture.
                 All in build/edits/fools-carousel/plates; a new call goes on where the last one stopped, two processes may share the work
    comp.py      light in the dust (marched through the depth), motes, bloom, ACES curve, grain, words (Bodoni Moda)
    develop.py   puts the regions together, draws the motion blur of the opening, runs comp.py over all pictures -> full_v.mp4
    sound.py     song at one constant gain + quiet wood, three deep hits, ticks of the lamps; "finals" writes edits/private and edits/out
    check.py     moves, smothered mate, beat grid; "final" also checks the finished files

Shots (beats): 0-46.5 the board from above, two beats per move, slow push, a dip to the fool on g4 (32) / 46.5-48 blackout / 48-54 one lamp on the queen / 54 Qg1+ /
60 Nxg1 / 63-71 the corner, 66 Nf2 mate / 71-76.2 from above: g1 g2 h2 red, the knight's step as light / 76.2-82 the king tips and is caught by his pawn / 82-90 the fool.

Textures: row 0 of an array is the first rank, bitmaps are handed over upside down (v = 0 is the first row).

Needs `pip install --target build/edits/fools-carousel/pylib --no-deps fast-simplification`. Dr.Jit hangs with one thread, use PHOTO_THREADS >= 2.
Font: Bodoni Moda (The Bodoni Moda Project Authors), SIL OFL 1.1, `fonts/OFL-BodoniModa.txt`. The date is the usual one, Greco's games come from manuscripts of the time.
