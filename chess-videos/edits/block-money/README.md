# block-money

Anderssen - Kieseritzky, London 1851, in a voxel world of our own (Blender/Cycles on the CPU, everything built from cubes in code). 788 frames, 26.3 s, 1080x1920, 30 fps.
Song: music_in/money-so-big.m4a from its first second, one constant gain. Beat k = 0.3237 + 0.43491 k s, bass drop at beat 19 = 8.587 s.

Before the drop: his losses in the order of the game (11...cxb5, 18...Bxg1, 19...Qxa1+), subtitles on the measured onsets of the voice, our own words.
From the drop on every ply from 20.Ke2 to 23.Be7 mate, each on a bass hit, 1.5 to 2 s apart; a flash and a new world, the board always at the same place.
Most sources say that Black resigned after 20.Ke2 and that the finish was announced or published, not played: hence "the finish as it was published" in the last picture.

    plan.py      beats, shots, cameras, words        voxels.py  the six pieces as grids of cubes      lands.py    landscapes and skies
    world.py     materials, board, gold, light       stage.py   one world with the board in it        gold.py     rigid bodies: what Black takes becomes gold
    film.py      3D pictures with depth (EXR)        finish.py  sky, haze, focus, type, whips, flashes, glow, grain       letters.py  pixel letters of the name tag
    sound.py     song + stone, gold, air             check.py   moves, beats, covered squares, flashes; "final" also the finished files
    preview.sh   half-size preview                   final.sh   full size: final.sh THREADS [SHOTS], resumable

    V=build/edits/block-money/venv/bin/python        # python3.13 -m venv, then: pip install bpy==5.3.1 chess opencv-python-headless pillow scipy numba OpenEXR
    $V gold.py; ./final.sh 4; $V finish.py frames fin; ffmpeg ... full_v.mp4; .venv/bin/python sound.py finals full_v.mp4; $V check.py final

Font of the subtitles: Lexend (SIL OFL 1.1, fonts/OFL-Lexend.txt). The version with the song is never committed.
