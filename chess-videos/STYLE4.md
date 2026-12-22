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
  music4.py        original track presets (drift / funk / trap / slowed) for the batch, seeded riffs
tools/render4.py   render (music sync, sync report, 3 deliverables), stills, drafts, --remux-audio, --no-sfx
tools/validate4.py the checks without rendering
tools/music4.py    generates + checks the 8 batch tracks -> assets4/music/manifest.json
scripts4/build_game.py               generic "mix" builder for any real game ending in mate (batch tool)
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

## Batch: the "mix" edit for any game (scripts4/build_game.py)

The owner liked both Réti deliveries (the 27.5 s full story on our track and the 19 s tighter template cut), so
the batch default mixes them. One command per game:

```bash
.venv/bin/python scripts4/build_game.py \
    --pgn "1.e4 e5 2.Nf3 d6 3.d4 Bg4 4.dxe5 Bxf3 5.Qxf3 dxe5 6.Bc4 Nf6 7.Qb3 Qe7 8.Nc3 c6 9.Bg5 b5 10.Nxb5 cxb5 11.Bxb5+ Nbd7 12.O-O-O Rd8 13.Rxd7 Rxd7 14.Rd1 Qe6 15.Bxd7+ Nxd7 16.Qb8+ Nxb8 17.Rd8#" \
    --id opera-game --white "Paul Morphy" --black "Duke Karl / Count Isouard" --black-short "DUKE & COUNT" \
    --event "Paris 1858" [--music funk-zugzwang_160] [--template music_in/song.mp3] [--target 26] \
    [--hook "own hook text"] [--render --workers 4]
# -> build/style4/classify_<id>.txt, scripts4/<id>.json (+ scripts4/<id>-template.json per --template)
# --render -> out4/<id>.mp4 (original track) + out4/<id>_silent.mp4 ; templates -> out4/private/<id>-template.mp4
.venv/bin/python tools/render4.py scripts4/<id>.json --frames 1,10,20        # stills first if you want
.venv/bin/python tools/sheet2.py out4/<id>.mp4 build/style4/sheets/<id> --every 0.5 --cols 8 --rows 7 --w 200
```

Without `--music` the next unused track of `assets4/music/manifest.json` is taken and the id is written into
its `used_by` (every video gets a different track). Everything shown is derived: moves verified with
python-chess (must end in mate), classes from `engine4/classify.py` (cached), "Mate in N" only when the classifier
and the validator's Stockfish depth-22 check agree and N ≤ 5 (longer: "It's a forced mate."), opening name from
the lichess list. `validate4.py` runs before every render.

**Story choices.** Key move (on the drop) = the winner's first brilliant, else great, move of the final
combination (the forced mate, up to 16 plies, or the last 9 plies), else the start of the forced mate, else the
mating move. Critical ply (on the build downbeat) = the loser's blunder/miss/mistake in the 6 plies before the
key move (BLUNDER pop, red flash, "A free knight?" on captures), else simply the opponent's last move. The two
worst other blunders/mistakes/misses before it get their own pop on a downbeat in the run-up.

**Mix structure (beats; 4 = a bar; all landings on the track's detected beats, sync cues ±1 frame):**

| part | length | picture |
|---|---|---|
| hook | 4 beats (≈1.5–1.9 s) | flash, "<Name> sacrificed the QUEEN…" (or "There was only ONE move…", "Mate in N. Can you see it?"), the key move flies in on beat 2 with its badge + pill |
| names | 2 beats + overlap | rewind to move 1, "<White> vs <Black>" / "<place> · <year>" |
| run-up | fitted | book 1 beat (opening name if room), middlegame 1 beat (2 beats when a beat < 0.4 s), last 4 plies before the critical one 2 beats, run-up pops on downbeats; captions never overlap a pop |
| critical ply | 1 bar | on a downbeat: BLUNDER pop (+ "MATE IN N FOR WHITE"), slam, red flash, punch |
| find it | 2 bars | "White to move." → "Mate in N. Find it.", riser, dim, slow camera push, glow, arrow, shatter, key move speed-ramped (inQuart 1.5 beats) |
| drop | beat 0 of the drop | key move exactly on the drop: flash, punch, sweep, leak, BRILLIANT pop (+ "QUEEN SACRIFICE"), eval slam |
| sequence | 2 beats per ply (1 beat if > 6 plies) | double check lines + DOUBLE CHECK text where true; long king hunts keep the whole board in view |
| checkmate | downbeat, 1 bar | CHECKMATE pop, mate marker, blocked escape squares |
| review | ≥ 2.5 s (6 beats at 140, 8 at 156–160) | engine-review card; the last 2 beats morph the board back to the hook position + framing (loop seam) |

Length fitting (`--target`, default 26 s, kept within 22–30 s): if too long, book moves become rapid half-beat moves
(small badges, no glow/pill), then plain middlegame moves (slow → 1 beat → half), then the earliest run of ≥ 6
rapid moves becomes a fluid `goto` morph ("Fast-forward to move N…"); the winner's captures/checks and the replies
are compressed last. If too short, middlegame moves slow down to 2 beats. Template cuts: the song's own pre-drop and
post-drop lengths are used (detected drop, or `--template-drop`); spare whole bars lengthen the calm "find it" hold
(as in the loved template cut); a short song intro drops the run-up pops and morphs the opening; no review card if
the song ends too soon after the mate (CHECKMATE lock-off to the end, as before).

**Engine fixes (affect every Stil 4 render, Réti included):**
* badge label pills are drawn in screen space after the zoom punch (`engine4/ui.py draw_pills`): they follow the
  punch but are clamped inside the safe zone (x 60…930, y 220…1520), so they no longer leave the frame;
* white flashes on the same frame are combined and capped at 0.42 (`engine4/render.py WHITE_FLASH_CAP`, colour
  flashes 0.6): the old drop frame measured median luminance 0.91 / darkest 2 % at 0.64 (washed out), with the 0.42
  cap the Opera drop frames measure median 0.61 and darkest 2 % at 0.37 (out4/opera-game.mp4, 19.87–20.0 s), so the pieces stay visible;
* a pill is not drawn when a big pop with the same class (BRILLIANT, BLUNDER …) overlaps it (one word at a time);
* eval bar flips (White's share on top) when the board is shown from Black.

## Song edits: an external song with a window and a main hit (private)

Third-party songs live in `music_in/` (git-ignored). Renders that contain them go only to `out4/private/`
(git-ignored); never commit either. The same cut is also written without the song as public
`out4/<id>_silent.mp4` and `out4/<id>_sfx.mp4`.

```bash
.venv/bin/python scripts4/build_game.py --no-main --pgn "<moves>" --id <game> --white ... --black ... --event ... \
    --song music_in/<file>.mp3 --song-name <slug> --song-hit <s> [--song-start <s>] [--song-end <s>] \
    [--song-stop <s>] [--target 26] [--render --workers 4]
# -> scripts4/<game>-<slug>.json ; --render -> out4/private/<game>-<slug>.mp4 + out4/<game>-<slug>_silent.mp4 + _sfx.mp4
# (render by hand: tools/render4.py scripts4/<game>-<slug>.json --music music_in/<file>.mp3 --no-sfx --public-extras)
```

The cut is the A structure: a calm, readable set-up, then BRILLIANT exactly on the main hit, then the mate right
after it, then the review card and loop seam, all inside the window. Every landing is on a beat detected by
`engine2/musicsync`.
* `--song-hit` snaps to the nearest detected beat, and the key move lands there (sync cue `drop`).
* `--song-start` snaps to the nearest bar line, counted back in whole bars from the hit. Without it, the start is
  chosen so that the set-up has its natural length for `--target`. When there is not enough song before the hit, the
  cut starts with the song itself (from 0.0 s).
* `--song-stop` is a hard end. The video ends exactly there (`music_fit.end`). The review card is dropped when it
  does not fit after the mate (it needs at least 2.5 s).
* `--song-end` ends the cut on the last beat before that time.

First song edits. Times are song seconds. Hits are refined to the detected beat, which musicsync verifies to ±1 frame.

| cut | song tempo | window | main hit (requested → beat) | mate | length |
|---|---|---|---|---|---|
| reti-tartakower-mythical | 109.44 bpm | 10.806 s → 36.06 s | 9.Qd8+ on ~27 → 26.333 s (beat 48, where the low end and full energy come in; 26.870 is the next beat) | 10…Kc7 11.Bd8# on a downbeat | 25.26 s |
| opera-game-polychrome2 | 86.49 bpm | 19.134 s → 48.41 s | 16.Qb8+ on ~39 → 38.896 s (beat 56, the hard return; musicsync's own drop guess was 67.4 s) | 17.Rd8# | 29.27 s |
| opera-game-ordinary-life | 136.71 bpm | 0.0 s → 19.12 s (whole template) | 16.Qb8+ on 14.56 → 14.559 s (beat 33; the earlier hit at 5.043 s is beat 11) | 17.Rd8# ≈ 16.3 s | 19.12 s, no review card |

### Builder fixes after the first song edits

* **Slow songs** (2 bars > 4.6 s, i.e. below ~105 bpm; Polychrome 2 at 86.5 bpm): the "<Side> to move / Mate in N"
  hold is ONE bar (≈2.8 s), both lines in one caption ("White to move. / Mate in 4."); spare whole bars never
  lengthen the hold any more (cap 4.6 s at every tempo). Without `--song-start` the window starts later instead; with
  it, the spare beats go to slower run-up moves. The mating sequence on slow songs is one ply per beat.
* **`--song-hit2 <s>`** (an earlier hit, e.g. 5.043 s in My Ordinary Life): the critical ply lands exactly there when
  moves follow it before the key move (they are spread over the longer segment), else the latest run-up pop
  (MISTAKE/BLUNDER of the loser) is anchored there (sync "beat").
* **Short songs**: when ≥ 2.2 s remain after the mate (to the hard stop), CHECKMATE holds ~0.9 s and a compact review
  card (≤ 5 rows, faster build-up) runs to the last frame; below 2.2 s CHECKMATE holds to the end as before.
* The hook caption is fully drawn on frame 0 (`"instant": true`); the names caption starts after the hook and is sized
  to stay on one line; "A free knight?" ends as the BLUNDER pop slams in; the key-move pop ends before a DOUBLE CHECK
  caption, and one-ply-per-beat sequences give the key move 2 beats; badge pills never sit on the move ticker.
* When "<Side> to move." and "Mate in N. Find it." cannot both stay readable (0.32 s/word) and gone a beat before the
  key move lands (fast tracks, 130–160 bpm), they become one caption ("White to move. / Mate in 2.").
* Caption highlights now match words with punctuation ("QUEEN…", "3."), so the hook's key word glows as intended.
* Main mixes keep ≥ 1.8 s of review card plus the 2-beat loop morph back to the hook at every tempo.
* `--key-ply N` overrides the key move (Canal: 13.Qxc6+ instead of 11.axb4, whose "sacrifice" is the a1 rook, not the capturing pawn); a pawn-capture key move never gets a "sacrificed the PAWN" hook.

### Batch 2 (6 games, all end in mate on the board; PGNs checked with python-chess)

| id | game | key move (drop) | main track | song cut |
|---|---|---|---|---|
| lasker-thomas | Ed. Lasker – G. A. Thomas, London 1912 | 11.Qxh7+ !! (king hunt, 18.Kd2#) | dark-808_140 | mythical (start 13.2 s) |
| immortal-game | Anderssen – Kieseritzky, London 1851 | 21.Nxg7+ (start of mate in 3) | trap-fianchetto_143 | mythical (start 8.6 s) |
| evergreen-game | Anderssen – Dufresne, Berlin 1852 | 21.Qxd7+ !! | cowbell-rush_156 | polychrome2 (start 22.25 s) |
| peruvian-immortal | Canal – NN, Budapest 1934 | 13.Qxc6+ !! (`--key-ply 24`; 11.axb4 !! shows in the set-up) | montagem-gambit_130 | ordinary-life (hit2 5.043) |
| gibaud-lazard | Gibaud – Lazard, Paris 1924 (Black wins) | 4…Ne3 ! (only move) | slowed-sacrifice_140 | polychrome2 (auto start) |
| teed-delmar | Teed – Delmar, New York 1896 | 7.Qxh5+ !! | reverb-rush_150 | ordinary-life (hit2 5.043) |

## Full-game cuts (`--full-game`, owner's request 2026-12-21)

The owner asked for longer videos that show **every move from 1.e4 to the key move** ("o pozisyona gelene kadar olan
tüm hamleleri de göstersin") and for **no more synthesized tracks of ours** ("kendi müziklerini üretme"): song cuts
only, on the owner's songs in `music_in/`. `--full-game` keeps the existing behaviour of the builder untouched (it is
opt-in) and changes only how the run-up is laid out:

```bash
.venv/bin/python scripts4/build_game.py --no-main --full-game --pgn "<moves>" --id <game> --white ... --black ... \
    --white-short ... --black-short ... --event "<place> <year>" \
    --song music_in/<file>.mp3 --song-name <slug> --song-hit <s> [--song-start <s>|0] [--song-hit2 <s>] [--song-stop <s>]
# -> scripts4/<game>-<slug>-full.json
.venv/bin/python tools/render4.py scripts4/<game>-<slug>-full.json --music music_in/<file>.mp3 --no-sfx --public-extras
# -> out4/private/<game>-<slug>-full.mp4 (song) + out4/<game>-<slug>-full_silent.mp4 + _sfx.mp4 (no song)
```

* **Every ply is played on the board**, with its badge (and pill for verdict classes), on the beat grid: no
  fast-forward morph, no half-beat book blur. One ply per beat; two per beat only when half a beat still lasts
  ≥ 0.345 s (`MIN_PLY_S`, i.e. ≤ ~87 bpm) and only if needed to fit. The last 4 non-book plies before the critical ply
  and the run-up pops (MISTAKE/BLUNDER/MISS of either side) get 2 beats, so the blunder reads; spare beats slow the
  middlegame down further (latest first).
* The story beats are kept: hook from frame 0 (key position + "<Name> sacrificed the QUEEN…", flash at frame 0 lowered
  to 0.25 so the first frame is readable; the hook text also covers the song's lead-in before its first beat), rewind,
  names + place/year, opening caption, BLUNDER pop, the short "<Side> to move / Mate in N" hold (≤ 4.6 s), the key move
  exactly on the drop, the mate right after it, CHECKMATE, the review card and the loop back to the hook.
* When it does not fit: the hook goes to 3 beats, the rewind to 1 beat (the first move starts as the rewind ends), the
  slow-downs before the blunder are given back (the last 2 stay), the run-up pops become pills only; then the builder
  stops with "need N beats, the window has M" (choose a later drop or start the song earlier). Never morphs.
* `--song-start 0` now means "the whole song from its first beat" (before, it snapped to a bar line counted back from
  the hit, which could skip the first beat).
* **Second hit (`--song-hit2`)**: the most telling ply that can land exactly on it does, with at most a 1-beat pause
  after it: move 1 itself when the hook + names fit before the hit ("start": the names stay up until 1.d4 lands on the
  hit), else a run-up pop, a great/brilliant move, a verdict pill, a capture/check or the first non-book move
  ("accent"); every hook/rewind length is tried and the best ply wins. The accent is one clean hit (white flash 0.32,
  zoom punch, kick, short light leak, no extra text).
* **Short songs** (the 19.12 s Ordinary Life template): the mate lands on the bar after the drop (the key move keeps 2
  beats when ≤ 3 plies follow; with 4 plies one per beat), CHECKMATE stays up to the last frame **above** a compact
  review card that starts 2 beats after the mate (card ≈ 1.9 s, CHECKMATE ≈ 2.8 s instead of 1.3 s of card before).
  Only games whose whole run-up fits before 14.559 s at ≥ 0.35 s per ply are cut to it.

Song facts used (librosa beats via `engine2/musicsync`, all hits on detected beats):
* **Mythical** (109.44 bpm): drops at 4.385 s (beat 8), 26.333 s (beat 48) and **48.379 s (beat 88**, the first hit
  after the 43.9–47.8 s break, exactly 40 beats after 26.333); energy stays high to ~95 s.
* **Polychrome 2** (86.49 bpm): hard return 38.896 s (beat 56), **67.400 s (beat 98**, the biggest sustained section,
  to ~86 s; musicsync's own drop), bridge 86.8–114 s, back at 114.56 s.
* **My Ordinary Life** template (136.71 bpm): hits 5.043 s (beat 11) and 14.559 s (beat 33), hard stop 19.12 s; the
  file's loudness is flat, so the hits are the owner's timings, snapped to beats.

Nine edits (the brief said ten but listed nine). The Peruvian Immortal (Canal–NN) did not fit My Ordinary Life, so it was cut to Polychrome 2 instead; see the notes below the table.
Times are video seconds unless marked "song"; the window is in song seconds; "s/ply" = gaps between consecutive plies
before the key move (one ply per beat on the grid, 2 beats before the blunder and on run-up pops).

| id | song | window (song s) | key move on (song s) | run-up (video s) | key / mate (video s) | length |
|---|---|---|---|---|---|---|
| lasker-thomas-mythical-full | Mythical | 0.000 → 40.52 s | 26.333 s | 20 plies: 3.32–19.68 s, 0.52–2.25 s/ply (median 0.54) | BRILLIANT/key 26.33 s, mate 34.97 s | 40.52 s |
| reti-tartakower-mythical-full | Mythical | 4.385 → 36.06 s | 26.333 s | 16 plies: 3.20–15.30 s, 0.52–1.13 s/ply (median 0.55) | BRILLIANT/key 21.95 s, mate 26.22 s | 31.68 s |
| immortal-game-mythical-full | Mythical | 10.806 → 58.00 s | 48.379 s | 40 plies: 3.28–30.85 s, 0.53–2.18 s/ply (median 0.56) | BRILLIANT/key 37.57 s, mate 41.86 s | 47.19 s |
| evergreen-game-polychrome2-full | Polychrome 2 | 17.741 → 79.88 s | 67.400 s | 40 plies: 4.18–45.61 s, 0.69–2.72 s/ply (median 0.72) | BRILLIANT/key 49.66 s, mate 55.21 s | 62.14 s |
| opera-game-polychrome2-full | Polychrome 2 | 2.742 → 48.41 s | 38.896 s | 30 plies: 4.09–30.44 s, 0.67–2.05 s/ply (median 0.70) | BRILLIANT/key 36.15 s, mate 38.93 s | 45.66 s |
| peruvian-immortal-polychrome2-full | Polychrome 2 | 5.475 → 48.41 s | 38.896 s | 24 plies: 4.08–29.14 s, 0.68–2.13 s/ply (median 0.69) | BRILLIANT/key 33.42 s, mate 36.20 s | 42.93 s |
| teed-delmar-ordinary-life-full | My Ordinary Life | 0.000 → 19.12 s | 14.559 s (2nd hit 5.043 s: accent on g5) | 12 plies: 2.83–9.36 s, 0.44–0.87 s/ply (median 0.44) | BRILLIANT/key 14.56 s, mate 16.36 s | 19.12 s |
| gibaud-lazard-ordinary-life-full | My Ordinary Life | 0.000 → 19.12 s | 14.559 s (2nd hit 5.043 s: start on d4) | 7 plies: 5.04–9.36 s, 0.44–0.87 s/ply (median 0.85) | BRILLIANT/key 14.56 s, mate 16.36 s | 19.12 s |
| reti-tartakower-ordinary-life-full | My Ordinary Life | 0.000 → 19.12 s | 14.559 s (2nd hit 5.043 s: accent on Nxe4) | 16 plies: 2.39–9.36 s, 0.42–0.85 s/ply (median 0.44) | BRILLIANT/key 14.56 s, mate 16.36 s | 19.12 s |

* Canal–NN (`--key-ply 24`, 24 plies before 13.Qxc6+) needs 45 beats before the drop on My Ordinary Life, the template has
  33 → cut to Polychrome 2 instead (38.896 s hit, start 5.475 s). The builder refuses rather than speeding moves up.
* Mythical 48.379 s carries the Immortal Game (40 plies before 21.Nxg7+); Polychrome 2 67.400 s carries the Evergreen
  (40 plies, 38.896 s would need 58 beats > 56).
* Render: `tools/render4.py scripts4/<id>.json --music music_in/<song>.mp3 --no-sfx --public-extras --workers 4`
  (≈ 2.3 fps on 4 cores: 3.8 min for a 19 s cut, ≈ 12 min for the 62 s Evergreen).


### Full-game cuts: batch 3 (5 games, all end in mate on the board; PGNs checked with python-chess)

Builder fixes (Stil 4 only: `scripts4/build_game.py`, `engine4/ui.py`; earlier videos were not re-rendered):
* **Camera clamp, `fit_view()`**: every camera key that frames a move puts the squares it is about fully inside a safe
  box (x 96…1040, y 236…1600) with room for the zoom punch (×1.08). The top edge moves down under a caption
  (`TOP_CAP` 440), the hook caption (`TOP_HOOK` 500) or a big pop (`TOP_POP` 580). If the squares cannot fit, the view
  widens up to the home span, then the centre shifts (in board space, through the board rotation). Used on the hook,
  the critical-move shot, find-it, the mating sequence (king + every from/to), checkmate/review and the impact shot.
* **`PILL_GAP` (18 px)**: a verdict pill is moved below (else above) any active caption or pop box
  (`UI._text_rects` / `_clear_of_text`), so it never touches the headline text.
* **Frame-0 hook**: full-game song cuts put the hook text/eval a lead-in early (`h0 = -(lead_s + 0.05)/beat`), so they are
  on screen at frame 0 (before, they appeared 1 frame late).
* **Run-up pops (MISTAKE/BLUNDER/MISS)**: the headline belongs to its ply only. In `--full-game` the next ply lands
  ≥ 2 beats after a pop (`story["pop_after"]`), and the pop ends, with its 0.2 s fade, before the next ply lands
  (`for = min(2.6, gap − fade)`). Before this fix a BLUNDER stayed over the reply's BRILLIANT pill (Rodzinski 9...Kd7).
  The hero/drop pop, CHECKMATE and the find-it hold keep their timing.

| id | game | song | window (song s) | key move | run-up (video s) | key / mate (video s) | length |
|---|---|---|---|---|---|---|---|
| alekhine-vasic-mythical-full | Alekhine–Vasić, Banja Luka 1931 (simul) | Mythical | 0.000 → 33.87 | 10.Qxe6+ on 26.333 s | 18 plies 3.32–19.68 s, median 0.54 s/ply | 26.33 / 28.47 (11.Bg6#) | 33.9 s |
| nimzowitsch-alapin-mythical-full | Nimzowitsch–Alapin, St Petersburg 1914 | Mythical | 12.994 → 55.86 | 17.Qd8+ on 48.379 s | 32 plies 3.31–28.66 s, median 0.57 | 35.38 / 37.54 (18.Re8#) | 42.9 s |
| glucksberg-najdorf-mythical-full | Glücksberg–Najdorf, Warsaw 1929 (Black wins) | Mythical | 8.658 → 55.86 | 21...Ne5+ on 48.379 s | 41 plies 3.24–32.99 s, median 0.56 | 39.72 / 41.88 (22...h5#) | 47.2 s |
| schulder-boden-polychrome2-full | Schulder–Boden, England 1850s (Black wins) | Polychrome 2 | 0.000 → 48.40 | 14...Qxc3+ on 38.896 s | 27 plies 4.10–34.61 s, median 1.02 | 38.90 / 41.67 (15...Ba3#) | 48.4 s |
| rodzinski-alekhine-polychrome2-full | Rodzinski–Alekhine, Paris 1913 (Black wins) | Polychrome 2 | 0.000 → 48.40 | 14...Be7 on 38.896 s | 27 plies 4.10–34.61 s, median 1.03 | 38.90 / 41.67 (15...Bh4#) | 48.4 s |

* Facts: Nimzowitsch–Alapin's place and date are disputed (a casual game after St Petersburg 1914, per DSZ July 1914).
  Glücksberg–Najdorf is given as 1928 or 1929, and the name is also spelled Gliksberg. Schulder–Boden was published in
  the *Chess Player* 1852-53 (no date or venue stated), hence "England · 1850s". For Rodzinski–Alekhine, most sources
  give 5...Qd7 (GameKnot: 5...Qe7).
* Not fitting My Ordinary Life: Alekhine–Vasić needs 35 beats before 14.559 s, the template has 33.
* Dropped (score or ending not reliable): Légal–Saint Brie (rook odds, reconstructed), Godai–Kieninger,
  Schulten–Morphy (ending disputed), Alekhine–Feldt and Tarrasch–Kürschner (no full score), Fischer–Reinhard.

## Batch 4: trending edit audios, resigned games, velocity preset (owner's request 2026-12-21)

The owner sent three new audios (an 1176 s compilation of trending edit audios with no timestamps, *Kage* and
*Night Dancer (slowed + reverb, best part)*) and later one short reel audio (17.06 s), all in git-ignored `music_in/`.
Song renders go only to `out4/private/`.

### Audio catalogue (`build/style4/audio_catalog.md`, `.json`; cuts in `music_in/segments/seg_XX.wav`)

The compilation was cut at its digital silences (< −85 dB) plus one fade (6:11), giving **30 segments**
(seg 06 = seg 18, the same audio twice). For each: start/end in the compilation, length, librosa tempo, the onset/RMS
hits (dB jump, beat index), an energy curve and a one-line character note. Kage, Night Dancer and the reel audio were
analysed the same way. Research (text only): edit audios are cut so the visual "snap" sits on the drop, and the
second or two before it are slowed (0.2–0.4×) and then snapped back on the beat. Transitions stay few, and every cut
is on a beat marker.

### `--resigned-mate`: games that ended by resignation

Modern top games rarely end in mate on the board. With `--resigned-mate` the PGN may end without mate, and the builder
does the following:

* plays **every real move** (with `--full-game`), each with its engine badge, then shows the caption
  `"<Loser> resigned. / Here's the mate he saw:"` (`--resign-text`, `--resign-pron`);
* appends **Stockfish's forced mate** from the final position (`engine_mate_line`: depth 30, one move at a time;
  each winner move must keep the shortest mate; at most mate in 6, `ENGINE_MAX_MATE`, else the builder stops);
* stores `game.engine_from` (the first engine ply), `resigned`, `engine_mate_in` and `engine_depth` in the script.

The engine plies are **visibly not real moves**:

* they have no verdict badge and no class glow; they get a cool-blue square glow (`theme.ENGINE_RGB`);
* each gets a dashed, translucent ghost arrow before it lands and a dashed outline on the ticker;
* a dashed, animated `ENGINE LINE · NOT PLAYED` tag stays on screen until the review card;
* the CHECKMATE pop gets the subtitle `ENGINE LINE`;
* the review card counts only the real plies (`recap.upto = engine_from`) and carries the note
  `"<LOSER> RESIGNED · ENGINE LINE NOT COUNTED"`.

The key move (on the drop) is always a real move. `validate4` checks all of this (`check_engine_line`):

* the last real position is a forced mate in ≤ 6 for the side that played the last real move;
* each winner engine move shortens the mate by exactly 1, and the line ends in mate after exactly N winner moves;
* no badge appears on an engine ply, the tickers are flagged, and the tag is on screen at every engine landing;
* the "resigned" caption comes before the line, and the recap stops at `engine_from`.

### Velocity preset (`--style velocity`, for short fast songs; id suffix `-velocity`)

Free creative form on the owner's 17 s reel audio, keeping the Stil 4 board, the badges on every real move and
9:16. In order:

1. **Kinetic hook**: the key position under 3 words, one per beat (`--hook-words`, default `POV:|you're the|ENGINE.`),
   with a short RGB split on the last word.
2. **Whip-spin rewind**: one beat, −360° with outExpo easing.
3. **Every ply on consecutive beats**: move 1 lands on `--song-hit1`; the start is chosen so the most telling ply
   (a great/brilliant move, a pop, a capture/check) lands exactly on `--song-hit2`, which gets a flash, punch,
   RGB split and leak. A camera sway runs every 8 plies.
4. **Near-freeze on the dip before the main hit** (4–8 beats): dim, slow push-in, one caption
   `Mate in N. Find it.`, riser glow and arrow.
5. **The key move snaps in on the hit**: speed-ramped, then BRILLIANT pop, white flash, zoom punch, 22 px RGB split,
   light leak and sweep.
6. **The mate** comes 2 beats later with one **inverted-colour flash**, then CHECKMATE.
7. **Hard cut to black** with one word (`--end-word`, default `GG.`) to the end of the song. There is no review card;
   the badges carry the engine story.

New UI cues (`engine4/ui.py`): `rgb` (channel roll, exponential decay), `invert`, `blackout`, `tag`. Readability rules
still apply: one caption at a time, ≥ 0.3 s per word, no ply under 0.35 s.

### Builder fixes

* The names/event caption stays up long enough for long event lines (`words_for(event) + 0.4` beats).
* On a one-bar find hold (4 beats at ~100 bpm), "White to move. / Mate in N." could still be up when the key move
  landed on the drop. Now the caption falls back to "Mate in N. Find it." when the long one needs more than 3 beats.

### The edits (song renders in `out4/private/`, `_silent`/`_sfx` in `out4/`)

Times are video seconds. "comp." is the time in the compilation, so the owner can name the song. "s/ply" is the gap
between consecutive real plies before the key move.

| id | game | audio (comp. time of the window) | key move / mate | plies, s/ply | length |
|---|---|---|---|---|---|
| carlsen-karjakin-kage-full | Carlsen–Karjakin, WCh rapid tiebreak g4, New York 2016 (Karjakin resigned) | Kage 0–75.9 s, drop 63.62 s | 50.Qh6+ (BRILLIANT) 63.62, engine line 50...gxh6 51.Rxf7# 69.32 / 70.63 | 99 real + 2 engine, 0.44–0.88 (69 at 0.44) | 75.9 s |
| peruvian-immortal-reel77059-velocity | Canal–NN, Budapest 1934 | reel 77059, whole 17.06 s; hits 1.94 / 9.55 / 13.37 | 13.Qxc6+ (BRILLIANT) 13.37, 14.Ba6# 14.89 | 27, 0.38 (1 beat at 157 bpm) | 17.06 s |
| teed-delmar-edit09-full | Teed–Delmar, New York 1896 | seg 09, 4:16.19 → 4:41.9, drop 4:33.68 | 7.Qxh5+ 17.49 / 8.Bg6# 19.84 | 15, 0.57–1.18 | 25.7 s |
| gibaud-lazard-edit12-full | Gibaud–Lazard, Paris 1924 (Black wins) | seg 12, 6:59.53 → 7:20.8, drop 7:12.55 | 4...Ne3 (GREAT) 13.02 / 6...Qxg3# 16.30 | 12, 0.41–0.83 | 21.2 s |
| reti-tartakower-edit26-full | Réti–Tartakower, Vienna 1910 | seg 26, 16:18.88 → 16:47.7, drop 16:38.34 | 9.Qd8+ 19.46 / 11.Bd8# 23.24 | 21, 0.46–0.94 | 28.8 s |
| alekhine-vasic-edit21-full | Alekhine–Vasić, Banja Luka 1931 | seg 21, 12:16.76 → 12:47.9, hit 12:39.82 (2nd hit 12:24.44: 4...Bxc3+) | 10.Qxe6+ 23.06 / 11.Bg6# 25.41 | 21, 0.54–1.20 | 31.2 s |
| immortal-game-edit10-full | Anderssen–Kieseritzky, London 1851 | seg 10, 5:22.16 → 5:59.0, drop 5:51.43 | 21.Nxg7+ (BEST) 29.27 / 23.Be7# 32.33 | 45, 0.37–1.45 (mostly 0.37 at 163 bpm) | 36.8 s |
| carlsen-ernst-night-dancer-full | Carlsen–Ernst, Wijk aan Zee 2004 | Night Dancer 0–49.9 s, return 39.30 (2nd hit 16.27: 11...Ngf6) | 27.Qe5+ (GREAT) 39.30 / 29.Qd7# 44.02 | 57, 0.59–1.18 | 49.9 s |

* Every cue is within 1 frame of the song's beat (largest offset 33.1 ms, on the velocity edit). All scripts pass
  `validate4` with 0 errors, and every output decodes with 0 errors at 1080×1920. Contact sheets are in
  `build/style4/sheets/<id>_00.jpg` (every 0.5 s) and `<id>_plies.jpg` (one tile per ply).
* The game facts were checked with python-chess and Stockfish.
  * Carlsen–Karjakin: some sources give 48...Qh2 instead of Qf2. ChessBase and US Chess give Qf2, which is used here.
  * Carlsen–Ernst: the famous 22.Rxh6+ is classed only "best", so the drop goes on 27.Qe5+ (great, "the only move").
  * Immortal Game: the key 21.Nxg7+ and 22.Qf6+ are both classed "best" (other moves also mate), so the drop has
    the impact effects but no BRILLIANT pop.
* Dropped: Kasparov–Topalov 1999 (the final position is +5.4, not a forced mate ≤ 6). No other modern 45+ move game
  could be verified move by move with the sources reachable here, so only one resigned-game edit was made.

### Batch 4 fixes (the rows below replace the Immortal, Night Dancer and Teed–Delmar rows above)

Builder and UI:
* **Impact pop for heroes that are not brilliant/great** (`impact_pop()` in `build_game.py`, used by the full-game
  and velocity builders). If the key move is only "best"/"excellent", the drop still gets a big pop, but it says only
  what is true: "MATE IN N" when Stockfish proves a forced mate from that move (the validator re-checks it on the
  board before that ply, through `claim_ply`), else "<PIECE> SACRIFICE" when a non-pawn piece is really given up,
  else nothing. The pill under it carries the real class ("BEST MOVE"). Never a fake BRILLIANT.
* `--source "<url …>"` is stored in `build_info.source` of every script (where the PGN came from).
* `--song-start-exact`: start the window on the beat nearest `--song-start`, without snapping to a bar line (for a
  song whose first bar is silent).
* `--white-disp` / `--black-disp`: shorter names for the "X vs Y" caption (e.g. "Gukesh" for "Gukesh Dommaraju").
* Resigned games: the "ENGINE LINE · NOT PLAYED" tag now starts after the "X resigned." caption has faded (it
  overlapped it by half a beat before).
* Review card: long names (PRAGGNANANDHAA) shrink to fit the card instead of running off it.

Edits (seg times are seconds in `music_in/segments/seg_XX.wav`; video times in seconds):

| id | game (source) | audio window, main hit | key move / mate | plies, s/ply | length |
|---|---|---|---|---|---|
| immortal-game-edit10-full | Anderssen–Kieseritzky, London 1851 | seg 10 from 18.51 (comp. 5:13.32), drop 56.62 | 21.Nxg7+ (BEST, pop "MATE IN 3") 38.10 / 23.Be7# 41.17 | 45, min 0.37, median 0.73 | 45.7 |
| carlsen-ernst-night-dancer-full | Carlsen–Ernst, Wijk aan Zee 2004 | Night Dancer from 0, hit 38.71 (2nd 16.27) | 27.Qe5+ (GREAT) 38.71 / 29.Qd7# 43.43 | 57, 0.59 | 49.3 |
| teed-delmar-edit09-full | Teed–Delmar, New York 1896 | seg 09 from 2.925 (comp. 4:19.12), drop 17.49 | 7.Qxh5+ 14.57 / 8.Bg6# 16.92 | 15, 0.58 | 22.8 |
| caruana-carlsen-edit10-full | Caruana–Carlsen, Norway Chess, Stavanger 2024, R4 (lichess masters R0tXcLA9 = broadcast) | seg 10 from 0 (comp. 4:54.81), drop 56.62 | 66...e2 (BEST, pop "MATE IN 5") 56.62 / engine line → 70...Qg1# 67.21 | 132 real + 8 engine, 0.37 | 71.7 |
| carlsen-gukesh-kage-full | Carlsen–Gukesh, Norway Chess, Stavanger 2025, R1 (lichess broadcast ZKCQ5mB7) | Kage from 26.76, return 91.70 (2nd 31.15) | 55.Re6+ (GREAT) 64.93 / engine line → 59.Rc6# 75.46 | 110 real + 7 engine, 0.44 | 80.7 |
| carlsen-praggnanandhaa-edit10-full | Carlsen–Praggnanandhaa, Norway Chess, Oslo 2026, R8 (lichess broadcast H07ptBkD) | seg 10 from 10.04 (comp. 5:04.85), drop 56.62 | 48...Qd4+ (GREAT) 46.58 / engine line → 54...Bf1# 58.67 | 100 real + 8 engine, 0.37 | 63.2 |

* Night Dancer: 39.30 is loud but has a weak attack; 38.71 (one beat earlier) is the strongest transient after the
  16.27 hit (kick + snare after the stutter gap), so the drop moved there. The mate lands on the next jump, 43.43.
* Teed–Delmar: seg 09 is almost silent for its first 2.9 s; the window now starts on the first onset (beat 5). The
  drop stays on 17.49.
* Immortal: the start moved one phrase later, so the run-up median is 0.73 s/ply (book moves stay at one beat). The
  velocity edit stays at 0.38 s/ply: its song is only 17 s and is already used whole.
* Carlsen–Gukesh: the lichess masters DB stops at 55.Re6+ (mate in 19 for the engine). The live broadcast records
  55...Kd5 with Black's clock, after which it is mate in 4; that version is used and named in `build_info.source`.
* Song reuse: seg 10's drop (56.62) is in three edits (Immortal, Caruana, Pragg) and Kage in two (Karjakin, Gukesh).
  Only these tracks are long and steady enough for 100+ plies at ≥ 0.35 s/ply.
* All six pass `validate4` with 0 errors; every output decodes with 0 errors at 1080×1920; every sync cue (drop,
  pops, mate) is within 1 frame of its beat.
* Dropped games: World Championship games (2021, 2023, 2024, 2026 matches) — none ends in mate ≤ 6; Gukesh–Carlsen
  Norway 2025 R6 (mate in 17); So–Caruana Sinquefield 2022 and Ding–Praggnanandhaa Norway 2024 (mate in 6, but no
  striking last move); Giri–Caruana 2024, Wei Yi–Carlsen 2025 (no great/brilliant finish); Gukesh–Pragg Superbet
  2024 (blitz playoff).

## Batch music (engine4/music4.py, tools/music4.py)

Eight original tracks, all synthesized (no samples, riffs generated from the seed on a minor/phrygian/harmonic-minor
scale, no melody from any song). Genres and tempi follow `content/edit_research.md` (drift phonk dominates edits,
phonk 130–160 bpm, Brazilian "montagem" ≈130, slowed templates, low-pass + reverb 1–2 bars before the drop).
Arrangement: intro (the video starts mid-intro) → 3-bar build (impact on its downbeat = the critical ply, riser,
snare roll, last bar half-time low-pass + reverb "slow-mo", last beat gated) → 6-bar drop (crash every 2 bars) → end
hit + tail. Every track has a soft broadband tick on every beat: without it librosa locked to half tempo on the
fast tracks.

```bash
.venv/bin/python tools/music4.py            # regenerate all 8 + checks -> assets4/music/manifest.json
.venv/bin/python tools/music4.py --check-only
```

| track | genre (drop) | bpm | drop | detected bpm / drop error |
|---|---|---|---|---|
| midnight-drift_145 | drift phonk | 145 | 23.172 s | 145.05 / −0.4 ms |
| cowbell-rush_156 | drift phonk (sped-up feel) | 156 | 24.615 s | 156.01 / −3.6 ms |
| montagem-gambit_130 | Brazilian funk / montagem | 130 | 25.846 s | 129.94 / +6.6 ms |
| funk-zugzwang_160 | Brazilian phonk | 160 | 24.000 s | 160.00 / −3.0 ms |
| dark-808_140 | dark trap / hard 808 | 140 | 24.000 s | 140.01 / −0.6 ms |
| trap-fianchetto_143 | dark trap / hard 808 | 143 | 23.497 s | 142.93 / −3.4 ms |
| slowed-sacrifice_140 | slowed + reverb → drift drop | 140 | 24.000 s | 140.05 / +3.3 ms |
| reverb-rush_150 | slowed + reverb → funk drop | 150 | 25.600 s | 150.06 / +8.3 ms |

All: −14.0 LUFS integrated, true peak −1.98 … −4.69 dBTP, 0 clipped samples; section loudness ≈ −16 (end of intro)
→ −14 (build) → −11 LUFS (drop). Nobody has listened to them; only these numbers were measured. Seeds matter for
the funk preset at 160 bpm: seeds 12/13/15/18 were tracked at half tempo, so `tools/music4.py` checks every track
(a FAIL row means: try another seed).

## The Ernst formula (song cuts, since 2026-12-21)

The owner's favourite is `carlsen-ernst-night-dancer-full`. New song cuts follow it:

- One song, unchanged and continuous; one move per beat, at least 0.5 s per move; every move from move 1; a real mate on the board.
- No puzzle prompt before the drop: no "to move" / "find it" caption, arrow or key-piece glow. The opponent's last move gets
  its badge, then a 3-4 beat breath (`--breath`) with a slow push-in, and the key move lands on the drop. `--puzzle` brings the
  old prompt back.
- The song is never ducked (`music_fit.constant_gain`, `engine4/audio4.py`) and stays at least 14 LU above the move sounds.
- Quiet intro (below about -17 LUFS): `--build-lift first,last` raises it by at most 6 dB up to the drop, volume only. Not for
  songs that are already loud, such as Mythical.
- Skip a near-silent song start. Double-check arrows are gone before the king moves.
- `tools/plies4.py` draws one tile per move and checks the move order and the mate.
