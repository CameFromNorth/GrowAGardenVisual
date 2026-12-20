# Stil 4 — colourful music-synced chess edit with engine move verdicts

English, 9:16 (1080×1920 only), made for TikTok. A real miniature is cut to a beat: hook in the first
second, quick book moves, a slow critical position, the brilliant move on the music's main hit, the mate on
a downbeat and an engine-review card at the end. Every move gets a verdict badge in the colour language
viewers know from game-review tools (teal `!!` Brilliant, blue `!` Great, green star Best, …), computed by
our own rules on a real Stockfish run. The badges, eval bar and text are our own design; no chess.com logo,
icon or wordmark is used.

```
engine4/
  classify.py      Stockfish move classification (expected points, Book/Forced/Brilliant/Great/Miss), cached
  timeline4.py     Stil 4 script -> engine2 Timeline (board) + UI timeline; "ply" cues pull badges/evals from data
  render.py        board renderer, derived from engine2/render.py (Stil 2 untouched): colourful theme
  sprites4.py      badges, label pills, text sprites (Poppins)
  ui.py            screen-space layer: eval bar + readout chip, move ticker, captions, BRILLIANT/BLUNDER pops,
                   engine-review card, zoom punch, light leaks
  validate4.py     chess truth + honest classification + text-claim + readability checks
  theme.py         palette and 1080×1920 layout (safe zones)
tools/render4.py   render (music sync, sync report, 3 deliverables), stills, drafts, --remux-audio
tools/validate4.py the checks without rendering
scripts4/build_reti.py               classifies the game and writes both scripts (edit timings live here)
scripts4/reti-tartakower.json        edit on our original track
scripts4/reti-tartakower-template.json   private cut for the owner's song template
assets4/music/queen-drift_140.wav    original track (engine2/music.py; .json = true grid for QA)
assets4/openings/*.tsv               lichess-org/chess-openings (CC0) — the Book list
out4/                                renders (out4/private/ is git-ignored)
```

## Quick start

```bash
.venv/bin/python scripts4/build_reti.py                       # engine table -> build/style4/classify_reti-tartakower.txt
.venv/bin/python tools/validate4.py scripts4/reti-tartakower.json -v
.venv/bin/python tools/render4.py scripts4/reti-tartakower.json --frames 1.3,17.3    # stills
.venv/bin/python tools/render4.py scripts4/reti-tartakower.json --draft              # 540×960 preview
.venv/bin/python tools/render4.py scripts4/reti-tartakower.json                      # out4/<id>.mp4, _sfx, _silent
.venv/bin/python tools/render4.py scripts4/reti-tartakower-template.json \
      --music music_in/gotham-my-ordinary-life-template.mp3                          # out4/private/<id>.mp4
.venv/bin/python tools/sheet2.py out4/reti-tartakower.mp4 build/style4/sheets/main --every 0.5 --cols 8 --rows 7 --w 200
```

Outputs: 1080×1920, 30 fps, H.264 High yuv420p CRF 20 (`-preset slow -tune film`), AAC 192 k, `+faststart`.
* `out4/<id>.mp4` — with our original track (music + impact SFX, −14 LUFS, ≤ −1 dBTP)
* `out4/<id>_sfx.mp4` — sound effects only (engine2 `audio.build(mode="sfx")`, −16 LUFS, muxed −0.8 dB for AAC headroom → measured −17.2 LUFS, −1.8 dBTP)
* `out4/<id>_silent.mp4` — no audio, for adding a TikTok sound in the app
* `out4/private/<id>.mp4` — cut to a third-party song (never committed)

Speed (4 cores, motion blur on): about 2.2 fps → ≈ 6 min for the 27.5 s video, ≈ 3.5 min for the 19 s template cut.

## Research → conventions applied (text-only research, nothing downloaded)

Sources were short-form edit guides (CapCut velocity/beat-sync guides, VideoProc/FlexClip velocity tutorials),
chess.com's public help page on move classification, and third-party TikTok safe-zone measurements. TikTok
publishes no official pixel margins; the measured figures disagree, so we use the strictest common set.

1. **Hook in the first second**: big text from frame 0 ("He sacrificed his QUEEN…") over a flash-forward of
   the brilliant move itself, then a rewind to move 1 (watch-to-the-end loop).
2. **Speed ramp into the hit**: the key move starts slow and accelerates (`inQuart`) so it lands exactly on the
   drop; the camera push into it also accelerates (`inCubic`), then an `outExpo` impact zoom.
3. **The hit is stacked**: white flash + zoom punch (screen scale +14 %, 0.13 s decay) + shake/chromatic kick
   + light leak in the badge colour + `BRILLIANT` text pop + eval-bar slam, all on the same frame.
4. **Lower the trigger density**: only the blunder, the brilliant move, the double check and the mate get
   flashes/punches; book moves are quiet (small brown badges, no pill).
5. **Beat grid for everything**: every move lands on a beat (book moves every beat, middlegame every 2 beats,
   critical moments on bar downbeats); `sync` cues are verified to ±1 frame against the detected beats.
6. **Calm, readable set-up before the hit** (owner's preference from the Stil 2 template test): one event per
   beat at most, a 2.5 s "White to move / Mate in 3. Find it." hold with a riser before the drop.
7. **Familiar verdict colours** read instantly: teal `!!`, blue `!`, green star/check, brown book, yellow `?!`,
   orange `?`, red `??`, pink `✕`; big classes get a springy pop, a ring burst and a label pill.
8. **Eval bar on the left** (white at the bottom) that animates smoothly and *slams* with an overshoot on
   decisive moves, with a readout chip (`+1.6`, `M3`, `#`).
9. **Safe zones** (1080×1920): text centred inside x 60–930, y ≥ 220 and ≤ 1520 (bottom 400 px and right 150 px
   carry TikTok's caption and buttons); the move ticker sits at y ≈ 1510, the eval bar at x 38–78.
10. **Photosensitivity**: flashes stay ≤ 0.9 and are never more than one per beat; add a flash warning in
    the post caption.

## Move classification (engine4/classify.py)

Stockfish 17, `Threads=1`, `Hash=64`, depth 20, MultiPV 4 → deterministic; cached in
`build/style4/cache/`. Expected points EP = 1/(1+e^(−0.00368208·cp)) (lichess's public win-probability
curve); mate for the mover = 1, against = 0. `loss = EP(best) − EP(played)` from the same multi-PV search
(the played move is searched with `root_moves` at the same depth when it is outside the PV list).

| class | rule |
|---|---|
| Book | the position after the move (and after every earlier move) occurs on a line of the lichess `chess-openings` list (EPD match, so transpositions count) |
| Forced | the only legal move |
| Best / Excellent / Good / Inaccuracy / Mistake / Blunder | loss 0 (or the engine's first choice) / ≤ .02 / ≤ .05 / ≤ .10 / ≤ .20 / > .20 (chess.com's published expected-points table) |
| Brilliant | Best/Excellent **and** a real sacrifice: after the engine's best reply the mover's material is ≥ 2 lower, and still ≥ 2 lower after the mover's next engine move (so trades/recaptures don't count), not a recapture; the mover is not worse afterwards (EP ≥ .5) and was not already winning without it (best non-sacrificing alternative EP < .97) |
| Great | Best, every other move ≥ .20 EP worse (only good move), not mate-in-1, not a recapture or capture of an undefended piece |
| Miss | the opponent's last move lost ≥ .10 and this move gives ≥ .10 back |

chess.com's own model is not public beyond the table and the one-line definitions ("a good piece sacrifice",
"the only good move"), so our Brilliant/Great/Miss rules are an approximation and are documented here, not
claimed to be chess.com's. The script stores the rows; `validate4.py` re-runs the classifier and fails on any
difference, and checks that each badge sits on the destination square of the ply that just landed.

### Réti vs Tartakower, Vienna 1910 (full table: build/style4/classify_reti-tartakower.txt)

1.e4 Book · 1…c6 Book · 2.d4 Book · 2…d5 Book · 3.Nc3 Book · 3…dxe4 Book · 4.Nxe4 Book · 4…Nf6 Book ·
5.Qd3 **Excellent** (loss .013) · 5…e5 **Inaccuracy** (.068) · 6.dxe5 **Best** · 6…Qa5+ **Inaccuracy** (.059) ·
7.Bd2 **Best** · 7…Qxe5 **Best** · 8.O-O-O **Best** · 8…Nxe4 **Blunder** (+1.6 → M3, loss .358) ·
9.Qd8+ **Brilliant** (queen sacrifice, mate in 3; best non-sacrificing alternative EP .59) · 9…Kxd8 **Forced** ·
10.Bg5+ **Great** (double check; every other move EP ≤ .10) · 10…Kc7 **Best** (both king moves are mated) ·
11.Bd8# **Best** + mate marker.

## Look

* Background: indigo → violet gradient with magenta / cyan / purple colour blobs; the board floats on a soft
  shadow with a dark-violet frame. Board: lavender-white and saturated violet squares; cburnett pieces with
  engine2's studio shading. Glows from/to squares in the verdict colour; checked king glows red.
* Badges: disc in the class colour with a white rim, top highlight and soft shadow, white glyph; big classes
  pop with `outBack` overshoot, a wobble and a coloured ring burst, plus a label pill (BRILLIANT, BLUNDER…).
* Text: Poppins ExtraBold, white with a dark stroke and shadow, key words in the verdict colour with a glow;
  words pop in one by one. Big pops (BRILLIANT / BLUNDER / CHECKMATE) slam in from 230 % with a short shake.
* Eval bar: rounded, dark backing, gold boundary line, readout chip above it; slams with overshoot and a
  white ring on decisive moves. Move ticker under the board: `9. Qd8+` + class pill.
* Engine-review card at the end: per player counts of every class that occurs, result, event, brand.

## Edit timeline (original track, 140 bpm, 27.5 s; times = song beats)

| beat | s | picture | music |
|---|---|---|---|
| 0–4 | 0–1.7 | hook: flash + "He sacrificed his QUEEN…", Qd8+ flies in, `!!` + BRILLIANT pill | intro |
| 4–6 | 1.7–2.6 | rewind to move 1, "Réti vs Tartakower / Vienna · 1910" | intro |
| 6–16 | 2.6–6.9 | 8 book moves, one per beat, "Caro-Kann. Pure theory." | intro |
| 16–30 | 6.9–12.9 | moves 5–8 every 2 beats with verdicts, captions | intro → build (beat 24) |
| 32 | 13.7 | 8…Nxe4 **BLUNDER** on a downbeat: red flash, punch, eval slam to M3 | build |
| 32–40 | 13.7–17.1 | "White to move." "Mate in 3. Find it." d-file glows, arrow, riser, speed-ramped queen | build |
| **40** | **17.14** | **9.Qd8+ BRILLIANT on the drop** (flash, punch, shake, leak, pop, eval slam) | drop A |
| 42 / 44 / 46 | 18.0 / 18.9 / 19.7 | Kxd8 (forced, queen knocked away) / Bg5+ GREAT, double-check lines / Kc7 | drop A |
| **48** | **20.57** | **11.Bd8# CHECKMATE** on a downbeat, mate marker, blocked squares | drop A |
| 52–64 | 22.3–27.5 | engine-review card, fade to black | drop A → end hit (beat 60) |

The owner's template cut (`reti-tartakower-template.json`, 19.12 s, hits at 5.04 s and 14.56 s): hook text
over the start position → a fast-forward morph to move 8 with "Réti vs Tartakower / Vienna 1910, move 8" →
8…Nxe4 BLUNDER on the 5.04 s hit → a calm 9.5 s hold ("But it's White to move." "Mate in 3." "Can you find it?",
arrow, riser) → 9.Qd8+ BRILLIANT on the 14.56 s main hit → Kxd8, Bg5+ double check, Kc7 → 11.Bd8# on the bar
start at 18.2 s → short CHECKMATE lock-off to the end of the audio.

## Music

`assets4/music/queen-drift_140.wav`: generated with `engine2/music.py` (no samples), 140 bpm, root MIDI 30,
swing 0.12, drive 2.7, seed 23, structure intro 6 / build 4 / dropA 5 / end 1 bars, tail 2.5 s. Drop A at
17.143 s (beat 40), end hit at 25.71 s. Regenerate:

```bash
.venv/bin/python -c "from engine2 import music; music.generate('assets4/music/queen-drift_140.wav', bpm=140, root=30, swing=0.12, drive=2.7, seed=23, structure=[('intro',6),('build',4),('dropA',5),('end',1)], tail=2.5)"
```

Nobody has listened to it; only the numbers were measured: −14.0 LUFS, peak −6.4 dBFS; detected tempo 139.9 bpm,
drop found at 17.144 s (true 17.143 s). In the delivered mp4: −14.2 LUFS, −1.05 dBTP after AAC; the strongest
low-band attacks sit at 13.718 / 17.146 / 20.588 s, i.e. on the blunder, the brilliant move and the mate frames.

## QA

* `tools/validate4.py` (run by render4 first): legality, mate at the end, classifier rows = engine, badge ↔ ply,
  eval readouts = engine, "Mate in N" = Stockfish mate in exactly N, "DOUBLE CHECK" = two checkers,
  "CHECKMATE" = checkmate, class pops = last ply's class, captions ≥ 0.3 s per word and inside the safe area.
* Sync report `build/style4/sync_<id>_<song>.txt` (all sync cues within 1 frame or the render stops).
* Contact sheets every 0.5 s in `build/style4/sheets/`.
