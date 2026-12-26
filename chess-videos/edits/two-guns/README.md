# stoppage-time

Vidmar – Euwe, Karlsbad 1929 (`edits/games/vidmar-euwe-1929.pgn`) as a night match. 1080x1920, 30 fps, 55.8 s, on beats 76 to 161.5 of the owner's
song (private, `music_in/montagem-signal-ultra-slowed.mp3`, 0.6527 s a beat).

**Idea.** Black is one touch from winning, White answers with four passes and one shot, and the scorer is the rook that went back to d1 on move 25 and
waited there. White pieces with blue light are ours, black pieces with a cold white edge are the rival. The ball is a point of light: every move is a pass.

| Beats | What |
|---|---|
| 76-80 | the white rook against the floodlights, then the black queen and the lone white king: "one touch from losing." |
| 80-101 | moves 1 to 21 as a time lapse, two plies a beat; the tail of the light leads the eye, the men that do not move step back |
| 101-124 | one ply a beat; 25.Rdd1 on 107, 31...Bxg2+ on 120, 32...Rc2+ on 122, 33...Qf4 on 124 at 90:00 |
| 124-129.5 | time stops: black and white print, the knight's eye, the five lines of light |
| 129.5-136.6 | 34.Re8+, 35.Rxf8+, 36.Nf5+ (opens the d-file and a3-f8 at once), 37.Qf8+!! on 136 |
| 136.6-146 | the goal, not played, in 3D: the king takes the queen and the light jumps loose (137), everybody stares, one runs; the rook of c2, the queen, the pawns, f7 miss him; his shadow on the king; the leap (140.7), slow motion while the bass is dead (141), the volley (143.25), the king's dive, the net on 144, seen twice |
| 146-150 | 38.Rd8 mate on the board |
| 150-153 | the board runs back, "black resigned before the shot." |
| 153-161.5 | the game once more from move 25, only the rook on d1 stands still; then the rook, and the first picture again |

**Files.** `tempo.py` the beat, `plan.py` every time and word · `scene.py` the film (`python scene.py [-g folder] [-r 0.5] <beats>` for stills) · `low.py` the
low cameras (hook, queen, eye, end) · `stadium.py` the 3D stadium · `look.py` light, print look, impact frames · `letters.py` type and clock · `fire.py`
blue fire (fluid simulation) · `ink.py` manga lines · `sound.py` song and stadium sounds · `shots3d.py` rook and eye (Mitsuba) · `facts.py` engine check ·
`check.py` all checks on the finished files.
**The goal:** `act.py` the play (who, where, how he leans, the light, the cameras) · `meshes.py` light pieces · `cord.py` the net (cord simulation) ·
`stage3d.py` the 3D pictures (Mitsuba, each the mean of many moments = true motion blur) · `fire3.py` fire that stays behind when he runs · `volley.py`
stadium, colour, torn grass, the arc of the kick.

**Rebuild** (from this folder; `V=../../build/edits/photo_set/venv/bin/python`, `P=../../.venv/bin/python`; once: `$V -m pip install fast-simplification`)

    $V shots3d.py rook 1.0 64; $V shots3d.py eye 1.0 48; $P fire.py portrait piece
    $V meshes.py; $V cord.py; $V stage3d.py clear
    $V stage3d.py go 136.62 146 0.75 16 3 1 full; $P fire3.py full        # 183 pictures; "go" skips pictures that exist
    $P render.py --workers 4          # out/stoppage-time_silent.mp4, _sfx.mp4, private/stoppage-time.mp4
    $P check.py

A test of the goal alone: `stage3d.py go 136.62 146 0.5 14 2 1 test`, `fire3.py test`, `render.py --draft --goal test --from 135.9 --to 146.6`.

Type: Saira (SIL Open Font License, `fonts/OFL-Saira.txt`). Everything else is made here.
