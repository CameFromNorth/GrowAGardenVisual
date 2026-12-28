# blindfold

Alekhine - Feldt, Tarnopol 1916: one of five games he played at once without seeing a board, in a military hospital. Two worlds: what his
rival had (a linen board in daylight, photo pieces) and what he had (the dark, in which the moves draw a board of light). From 15.Nf7!! on both
are one: evening, and the pieces he moves are the lamps. Song: My Ordinary Life (boosted, sped up), first sample to beat 64 (38.0 s), one constant
gain. The last frames are the first one again.

```bash
edits/photo_set/setup.sh                                     # once: photo pieces (shared)
.venv/bin/python edits/blindfold/weave.py                    # gauze textures
.venv/bin/python edits/blindfold/cloth.py                    # the bandage as cloth, wound around the knight's head
.venv/bin/python edits/blindfold/cloth.py fall               # ... coming loose
P=build/edits/photo_set/venv/bin/python                      # pictures (Mitsuba): opening, close-up, threads, sheet, end, falling bandage
$P edits/blindfold/portrait.py hook 1.0 128; $P edits/blindfold/portrait.py close 1.0 64; $P edits/blindfold/yarn.py .5 48
$P edits/blindfold/sheet3d.py; $P edits/blindfold/portrait.py after 1.0 80; $P edits/blindfold/portrait.py fall .5 24
.venv/bin/python edits/blindfold/measure.py                  # song onsets for check.py
.venv/bin/python edits/blindfold/scene.py 0 13 33 50.5 62    # stills by song beat -> build/edits/blindfold/stills
.venv/bin/python edits/blindfold/render.py --draft           # half size, or --from 20 --to 34 for a part
.venv/bin/python edits/blindfold/render.py --workers 4       # edits/private, edits/out (_silent, _sfx)
.venv/bin/python edits/blindfold/check.py
```

* `plan.py`: the poem, all landings and times in song beats. `words.py`: every line is first correct braille (grade 1), then letters.
* `scene.py`: the two worlds, camera (`DIVES`), the wipes between them (`EDGES`), light (`ambient`, `evening`), the knight behind the board (`watcher`).
* `neon.py`: the pieces as lines, traced from the same solids as the photo pieces. `fast.py`: numba/OpenCV layers.
* `cloth.py`, `weave.py`, `yarn.py`, `portrait.py`, `sheet3d.py`: gauze, threads, bandaged knight, hospital sheet; all made here, no photos.
* `facts.json` (`facts.py`): Stockfish 17. 15.Nf7 is the best move (+4.8, next +3.0); 16...Kxe6 17.Ng5 is mate (marked "not played"); after 17.g4
  every reply allows mate in one. "Blindfold" is only the name of this way of playing: the words do not claim that he wore one.
* Font: Atkinson Hyperlegible Next, static cut at weight 720 (SIL OFL 1.1, licence in `fonts/`).
