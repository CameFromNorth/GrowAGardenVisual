# puppet-king

Polugaevsky - Nezhmetdinov, Sochi 1958 (0-1), as a puppet play: the white king hangs on red strings, and the giant black king behind the
board holds the control. White really has only one legal move at six of the checks, and the tag at the king counts them.
Song: Discord remix (Eurobeat Brony), from its first sample to beat 160 (45.8 s), one constant gain. The last frame is the first one again.

```bash
edits/photo_set/setup.sh                                                       # once: photo pieces (shared)
build/edits/photo_set/venv/bin/python edits/puppet-king/giant.py 1.0 80 --mesh # once: the puppeteer and his wooden control
.venv/bin/python edits/puppet-king/measure.py                                  # once: song onsets for check.py
.venv/bin/python edits/puppet-king/scene.py 0 28.9 98 156.2                    # stills by song beat -> build/edits/puppet-king/stills
.venv/bin/python edits/puppet-king/render.py --draft                           # half size, or --from 94 --to 114 for a part
.venv/bin/python edits/puppet-king/render.py --workers 4                       # edits/private, edits/out (_silent, _sfx)
.venv/bin/python edits/puppet-king/check.py
```

* The subtitles are a small poem about the puppet: he thinks he is free, closes the door, runs, and the strings pull tighter until the curtain falls.
* `plan.py`: every time (landing beat of all 66 plies, subtitles, tags). The opening freezes in the song's silences on beats 10 and 18; the camera
  flies up in the silence on 26; the puppeteer is lit on the hit on 28; 24...Rxf4 lands on the chorus (96); every later check lands on a strong beat.
* Verse (32-92): one dive or picture per strong moment (`DIVES` in `scene.py`): 10...Qh4, 12.O-O, the pawn storm in three steps, the giant queen on
  18...Qh3, the king stepping out. In between the whole board is in view. A new collage page on every hit of the song (`_sets`), brightness in `LIFT`.
* `scene.py`: the 2.5D stage (camera, strings, pieces, tags, film look). Motion blur is real: up to 26 instants are averaged per frame.
* `collage.py`: book pages, diagrams, torn paper, halftone pieces, the board. `print_*.py`: the inked diagram pieces. All drawn in code.
* `evals.json`: Stockfish 17, depth 22-26 (`engine_table.py`). 24...Rxf4 -2.6, next best +3.2.
* Fonts: Old Standard TT, Jersey 20 (SIL OFL 1.1, licences in `fonts/`).
