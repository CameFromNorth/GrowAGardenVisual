# stoppage-time

Vidmar – Euwe, Karlsbad 1929 (`edits/games/vidmar-euwe-1929.pgn`) as a night match. 1080x1920, 30 fps, 55.8 s, on beats 76 to 161.5 of the owner's
song (private, `music_in/montagem-signal-ultra-slowed.mp3`, 0.6527 s a beat).

**Idea.** Black is one touch from winning, White answers with four passes and one shot, and the scorer is the rook that went back to d1 on move 25 and
waited there. White pieces with blue light are ours, black pieces with a cold white edge are the rival. The ball is a point of light: every move is a pass.

| Beats | What |
|---|---|
| 76-80 | the white rook against the floodlights, then the black queen and the lone white king: "one touch from losing." |
| 80-97 | moves 1 to 17 as a time lapse, two plies a beat; the tail of the light leads the eye, the men that do not move step back |
| 97-128 | one ply a beat; 25.Rdd1 on 111, 31...Bxg2+ on 124, 32...Rc2+ on 126, 33...Qf4 on 128 at 90:00 |
| 128-133.5 | time stops: black and white print, the knight's eye, the five lines of light |
| 133.5-142 | 34.Re8+, 35.Rxf8+, 36.Nf5+ (opens the d-file and a3-f8 at once), 37.Qf8+!! on 141, when the bass dies |
| 142-144 | the shot, one movement without a cut (not played) |
| 144-150 | 38.Rd8: the net, then the mate on the board |
| 150-153 | the board runs back, "black resigned before the shot." |
| 153-161.5 | the game once more from move 25, only the rook on d1 stands still; then the rook, and the first picture again |

**Files.** `plan.py` every time and word · `scene.py` the film (`python scene.py [-r 0.5] <beats>` for stills) · `low.py` the low cameras (hook, queen, eye,
shot, net) · `stadium.py` the 3D stadium · `look.py` light, print look, impact frames · `letters.py` type and clock · `fire.py` blue fire (fluid
simulation) · `net.py` the goal net (cord simulation and Mitsuba pictures) · `shots3d.py` rook and eye (Mitsuba) · `ink.py` manga lines · `sound.py`
song and stadium sounds · `facts.py` engine check · `check.py` all checks on the finished files.

**Rebuild** (from this folder; `V=../../build/edits/photo_set/venv/bin/python`, `P=../../.venv/bin/python`)

    $V shots3d.py rook 1.0 64; $V shots3d.py run 0.85 32; $V shots3d.py eye 1.0 48
    $V net.py sim; for f in $(seq 10 51); do $V net.py shot $f 0.75 24; done
    $P fire.py portrait run piece
    $P render.py --workers 4          # out/stoppage-time_silent.mp4, _sfx.mp4, private/stoppage-time.mp4
    $P check.py

Type: Saira (SIL Open Font License, `fonts/OFL-Saira.txt`). Everything else is made here.
