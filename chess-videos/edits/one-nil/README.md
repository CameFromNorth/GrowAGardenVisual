# one-nil: the mate is the goal

A win in chess is written 1-0, one goal in football is 1-0. Morphy's opera game (Paris 1858, 33 plies, mate 17.Rd8#) is played by marble and
obsidian statues on a mown checkerboard pitch in a night stadium; the rook that mates runs the whole d-file, the ball goes past the king into the net.
851 frames, 1080x1920, 30 fps, song `music_in/matushka-ultrafunk.mp3` beats 10 to 62 (second = .18 + .5456 * beat), drop and mate on beat 48.

The blue rook is the **h1** rook: the a1 rook castles to d1, takes d7 and is taken there; 14.Rd1 is the h1 rook, and he mates.
The minute on the scoreboard is the move number.

| file | what |
| --- | --- |
| `plan.py` | all timing, cameras, words, movement of statues and ball (pure numpy) |
| `world.py` | stadium, crowd, grass blades, statues, goal, net, ball, lights: everything generated in code (Blender 5.3 as `bpy`, Cycles on the CPU) |
| `film.py` | renders 3-D pictures to `build/edits/one-nil/TAG/*.exr`; existing files are kept, so it can be stopped and started again |
| `finish.py`, `fx.py`, `comp.py`, `look.py` | haze and beams, rain, spray, turf, blue fire, drawn lines and brackets (true 3-D, with the depth of the picture), screen, type, tone |
| `sound.py` | stadium, turf and ball sounds from noise and sine waves; mix with the song at one constant gain |
| `check.py` | statues against PGN, beats, picture format, decode, song gain, true peak |
| `shots.py`, `stills.py` | the first three test stills |

High camera: a whole picture is rendered only for the start position; after that only the part in which a statue or its shadow moves.

```bash
P=build/edits/one-nil/venv/bin/python
python3.13 -m venv build/edits/one-nil/venv && build/edits/one-nil/venv/bin/pip install bpy==5.3.1 chess opencv-python-headless OpenEXR pillow scipy numba scikit-image
$P edits/one-nil/meshes.py                          # once: our own Staunton set with a taller cross and a deeper bishop's cut
# fonts (OFL): SairaExtraCondensed-{Medium,Bold,ExtraBold}.ttf from github.com/google/fonts into build/edits/one-nil/fonts
edits/one-nil/final.sh                                          # film.py in chunks: about 3 h on 4 cores, resumable, gives way to other renders
$P edits/one-nil/finish.py final pieces procs=4                 # resumable
$P edits/one-nil/sound.py
$P edits/one-nil/finish.py final join edits/private/one-nil.mp4 sound=build/edits/one-nil/mix.wav
$P edits/one-nil/check.py edits/private/one-nil.mp4 edits/out/one-nil_sfx.mp4 edits/out/one-nil_silent.mp4
```
The version with the song is never committed.
