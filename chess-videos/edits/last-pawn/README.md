# last-pawn

Ortueta - Sanz, Madrid 1933 (0-1). Every piece is a candle. A captured piece throws its shadow on the wall once more, large, and goes out.
Three black pieces are given up for one pawn (31...Rxb2!!); their flames do not go out, they fly over to him. The crown that his fire forms at
the end is a picture for the queen he is about to become: White resigned after 35...c2, he was never promoted, and nothing says he was.
Song: I Will Survive, 18.475-68.74 s, one constant gain. The last picture is the first one again.

```bash
edits/photo_set/setup.sh                                   # once: renderer and the shared set of pieces
edits/last-pawn/build.sh pictures                          # board pieces in six lights, the falls (about an hour on 4 cores)
.venv/bin/python edits/last-pawn/check.py engine           # moves, counter, words, camera, engine
.venv/bin/python edits/last-pawn/render.py --beats 2.5,64.05,92.6 --name s     # stills by song beat -> build/edits/last-pawn/stills
.venv/bin/python edits/last-pawn/render.py --draft --most 4                    # half size, few instants per frame
edits/last-pawn/build.sh film                              # full render, sound, edits/private and edits/out, checks
# only a part: whole groups of 150 frames are rendered again and joined, the rest stays bit for bit
.venv/bin/python edits/last-pawn/render.py --workers 4 --range 1200,1500 --dst part_v.mp4 && .venv/bin/python edits/last-pawn/splice.py 1200 1500
```

* `plan.py`: every time in beats of the song (122 bpm; k = 0 is the first drum, 21.538 s). One ply per beat up to 31.Na4 on 61; 31...Rxb2 lands
  on 64, the title line. The falls start on the blow (66, 71, 78), meet the floor one beat later, their light arrives another beat later.
  White's king falls on 84, the last picture starts on 87. The first second and the last one are the same picture.
* `table.py`: the board. Each flame lights squares, wall and neighbours (`_light`, `_wall`; a piece is a mix of six pictures of itself, one per
  light), throws shadows and is mirrored in the polish. The base light sinks with the number of flames (`Show.table` in `render.py`).
* `shots.py`, `photo.py`: the big pictures (Mitsuba), rendered in separate light passes; `pics.py` puts them together with living flames.
* `fire.py`: flames, smoke, sparks, the crown. `letters.py`: type that catches fire and burns out. All computed.
* `render.py`: camera, words, light, dives. Motion blur is real: up to 40 instants are averaged per frame.
* Font: Fraunces (SIL OFL 1.1, licence in `fonts/`).
