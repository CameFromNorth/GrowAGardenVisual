# two-queens

Adams - Torre, New Orleans 1920 (all 45 plies, 1-0 by resignation) as a film about jealousy: two queens, one king, a night of rain and roses.
The black queen guards her king (she has to hold e8), the white queen follows her across the board and offers herself four times (18.Qg4, 19.Qc4,
20.Qc7, 23.Qxb7); every capture of her loses to mate in two on the back rank (`check.py` proves it). After the resignation the line that was not
played: 23...Qxb7 24.Rxe8+ Rxe8 25.Rxe8 mate, in silver light, with the rain hanging still in the air, marked "not played" all the time.

Whether this game was really played is disputed (Edward Winter, "Adams v Torre - A Sham?"): the film only says "adams - torre, 1920".

Song: music_in/my-jealousy-sped-up.mp3, one stretch from 4.891 s, 47.7 s, one constant gain. **144.0 bpm**, beat k at .3075 + .416667 k s.
The bass is silent for three beats before beats 64, 96 and 112: its three returns carry 18.Qg4, the fall of the black queen and the mate.
The city lights up when the bass enters (beat 32). Plies 1 to 34 every 1.5 beats (.625 s). 1431 frames, 1080x1920, 30 fps.

    plan.py      beat grid, landings, cuts, the game and the line that was not played
    tex.py       plum marble and wine-red stone, water film and beads, the city out of focus and its reflection
    meshes.sh    our own Staunton set (edits/photo_set/solids.py) lighter, with a wider crown and tall crosses
    world.py     Blender 5.3 as `bpy`: materials, the two dressed queens, the rose (a formula, no model from outside), light
    cam.py       the one camera of the board film
    bake.py      every piece on every square it ever stands on: colour, matte, and what it does to the wet stone (shadow, mirror image, light),
                 split into key light, city light and a queen's own light. Resumable
    shots.py     the three full 3D shots: A face to face and the fall, B the mate, C alone in the rain. Resumable, one exr a frame
    film.py      compositing in linear light, moods, camera, rain rings, petals, words, finish. film.py final 1/3 writes pieces of 53 frames
    sound.py     song, stone, water and rain sounds; "finals" writes edits/private and edits/out
    check.py     moves, claims, beats, what is in the picture; "final" also the finished files
    build.sh     everything in order (about 3.5 h on 3 cores)

Font: Cormorant (Christian Thalmann), SIL OFL 1.1, `fonts/OFL-Cormorant.txt`. Everything else was made for this film.
The version with the song is never committed.
