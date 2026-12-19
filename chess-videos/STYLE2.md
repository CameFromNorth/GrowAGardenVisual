# Stil 2 — wordless cinematic chess (glow / camera / impact)

A second, independent style next to Stil 1 (`engine/`, untouched). No voice, no captions,
no avatar: a greyscale board floating in black, a moving camera (push-ins, pull-outs,
rotations, 45° diamond views), glowing squares with soft bloom, black arrows with a white
halo, corner badges (`!!`, `!`, star, forced-arrow, `#`, blocked `×`), "M1"-style threat
labels, red curved check/attack lines, flashes, pieces that hop, spin and get knocked away
with real motion blur — plus an original synthesized sound-design bed.

```
engine2/                    the Stil 2 renderer (python package)
  timeline.py               JSON shot script -> Timeline (python-chess for every move), camera/pieces/FX at time t
  render.py                 cairo vector layers + numpy/OpenCV light & post (bloom, motion blur, grain, flashes)
  sprites.py                shaded pieces (from cburnett SVG) as mip chains, badges, labels, coordinates
  audio.py                  synthesized sound design (-16 LUFS, -1 dBTP ceiling)
  director.py               auto-director: position + move list -> complete shot script
  validate.py               chess-truth checks (Stockfish): M<n> labels, check lines, mate/forced badges, blocked squares
  ease.py, jsonfmt.py       easing curves, compact script formatter
tools/render2.py            render (square + vertical), stills, drafts, --auto
tools/validate2.py          legality + truth check of a script (run first)
tools/compare2.py           reference frame | our frame side by side  -> build/style2/compare_*.png
tools/sheet2.py             contact sheets (every N s, or every frame of a range) -> build/style2/sheets/
tools/tile2.py              tile a few stills
tools/audio_check2.py       numeric audio QA: LUFS, true peak, clipping, spectrum, onset sync vs timeline hits
scripts2/demo-philidor.json hand-tuned demo (Philidor's legacy, smothered mate)
scripts2/auto-*.json        auto-director output
assets2/fonts/              PT Serif (labels; OFL)
out2/                       rendered videos
```

## Quick start

```bash
.venv/bin/python tools/validate2.py scripts2/demo-philidor.json -v           # legality + Stockfish truth check
.venv/bin/python tools/render2.py scripts2/demo-philidor.json --draft         # 540p, no blur/grain, ~40 s
.venv/bin/python tools/render2.py scripts2/demo-philidor.json --frames 3.2,21.6   # full-quality stills
.venv/bin/python tools/render2.py scripts2/demo-philidor.json                 # final: square + vertical
.venv/bin/python tools/render2.py scripts2/demo-philidor.json --format vertical --sfx-only
.venv/bin/python tools/render2.py --auto content/plan.json --slug boden-mati  # auto-directed cut
.venv/bin/python tools/render2.py scripts2/demo-philidor.json --remux-audio     # re-synthesise sound only
.venv/bin/python tools/sheet2.py out2/demo-philidor_1080x1080.mp4 build/style2/sheets/demo --every 0.5
.venv/bin/python tools/audio_check2.py out2/demo-philidor_1080x1080.mp4 scripts2/demo-philidor.json
```

Output: `out2/<id>_1080x1080.mp4` and `out2/<id>_1080x1920.mp4`, 30 fps, H.264 High
yuv420p CRF 17 (`-preset slow -tune film`), AAC 192k, `+faststart`.
`--no-audio` renders silent video, `--sfx-only` drops the drone/heartbeat bed and keeps the
effects (for laying your own music under it). `render2.py` refuses to render a script that
fails the truth check (`--skip-check` overrides).

Speed (4 cores): ≈ 4.8 fps for 1080×1080 and ≈ 2 fps for 1080×1920 with motion blur
→ ≈ 4 + 9 min for the 36 s demo in both formats (≈ 20 MB / 4.5 Mbit/s for the square file).
`--draft` (540p, no blur/grain) runs ≈ 20–40 fps.

## How it renders (why it looks like real light)

* **Vector everything, every frame.** Board, arrows, curves, glows are cairo paths in board
  coordinates under the camera transform; pieces are drawn from mip chains rasterised once
  from SVG at 1024 px, so at any zoom the sprite is *down*-sampled (no upscaled bitmaps).
* **Layers.** `B` board · `P` paint (glow squares, label tint, arrow/curve halos; half res) ·
  `A` additive light (light sweep, halo spill, shard sparkle) · `M` arrow bodies (under the
  pieces, like the reference) · `O` shadows, pieces, label text, badges.
* **Glow = soft-edged colour + luminous spill.** `P` is blurred (σ = 0.14 square) and its
  coverage boosted so the square's core stays solid colour with a soft edge, then a
  two-radius haze (0.45 / 1.1 square) is *added* — radii are in board units, so glows scale
  with the zoom like light on a real surface.
* **Motion blur.** Each output frame averages N sub-frames over a 180° shutter; N adapts to
  the fastest on-screen motion (camera corners, moving/rotating pieces, ≤ 40), so streaks
  are continuous and static holds cost one sub-frame. Never blended across a cut.
* **Post.** Impact exposure kick + chromatic split, white/red/black flashes (white holds ~2
  frames then decays like the reference), filmic highlight shoulder, vignette, fine
  per-frame grain (dithers the dark gradients against banding).
* **Camera.** Keys interpolate centre linearly, zoom in log space, rotation linearly, with any
  easing; plus a slow drift so no hold is ever frozen; impact shake. `at: [squares]` keys
  auto-fit the squares (rotation-aware, badge margin) and slide the frame toward the board
  centre as far as the subject allows — so corner subjects don't leave half the frame black,
  especially in 9:16.

## Shot script schema (`scripts2/<id>.json`)

Top level: `id`, `title`, `fen`, `orientation` (`white|black`), `bpm` (all shot/cue times are
**beats** when `bpm` is set; 100 bpm = 0.6 s/beat — cuts and hits land on the grid like the
reference's edit), `seed`, `shots` (played in order).

**Shot**: `name`, `dur` (beats; or `sec`), `dim` (0..1 board darkening; glows/pieces stay
bright), `dim_fade`, `transition` (`cut` · `flash` white · `red` · `fade_in`), `flash`
(strength), `cam`, `cues`.

**Camera** — either `keys` or a `preset`:
* `{"keys": [{"t": 0..1, "at": <target>, "span": n | "pad": n, "rot": deg, "rot_v": deg,
  "span_v": n, "offset": [dx,dy], "ease": name}, …], "drift": {"rot": deg/s, "zoom": 1/s},
  "follow": "<square>" | "captured", "follow_w": 0..1}`
  * `at`: a square (`"g8"`), `"board"`, `[x, y]` board units, or a **list of squares** — with
    no `span` the key auto-fits them (`pad` squares of margin) at that rotation.
  * `span` = squares across the frame **width**. In 9:16 explicit spans are cropped a little
    for wide shots; `span_v` / `rot_v` override span / rotation for the vertical render only
    (e.g. turn a horizontal diagonal into a vertical one).
  * `follow`: camera centre tracks the piece standing on that square when the shot starts
    (`"captured"` = the last captured piece, for knock-away close-ups), blended by `follow_w`.
* Presets: `wide`, `diamond` (45°, whole board), `push_in`, `pull_out`, `impact` (fast
  outExpo punch), `orbit`, `static`; each takes `at`, `span: [from, to]`, `rot: [from, to]`,
  `ease`, `from_at`.
* Eases: `linear inOutSine in/out/inOutCubic in/out/inOutQuart in/out/inOutExpo outBack
  outBackSoft slowmo outInCubic` (`slowmo` = fast in, long hang, fast out: a speed ramp).

**Cues** (`at` = beats from shot start, `for` = optional lifetime in beats; otherwise they
persist until a `clear`):

| `do` | fields | effect |
|---|---|---|
| `move` | `uci`, `san`?, `dur`, `style` (`auto`→knight `hop` / `slide` / `fly`), `ease`, `spin`, `kick`, `knock` {`speed`,`grow`,`turn`,`spin`,`flip`,`life`}, `whoosh` | legal move (python-chess); captures knock the victim away (tumbles toward the camera, motion-blurred) |
| `goto` | `fen`, `dur` | animate every piece to another position (rewinds / "what if") |
| `glow` | `sq` (one or list), `color` (`red teal green blue yellow pink orange` or [r,g,b]), `intensity`, `pulse`, `stagger` | glowing square |
| `badge` | `sq`, `kind` (`brilliant !!`, `great !`, `best`/`good` star, `forced` arrow, `blunder ??`, `mistake ?`, `inaccuracy ?!`, `mate #`, `check +`), `corner`, `size` | corner disc |
| `label` | `sq`, `text` (`"M1"`), `color` | pale label square with serif text (`M<n>` is engine-verified) |
| `arrow` | `from`, `to`, `draw` (beats), `end` (`"edge"` stops at the target's border), `start`, `halo`, `halo_color`, `style` (`black` or a colour) | thick arrow with white halo, drawn on |
| `curve` | `from`, `to`, `color`, `bend`, `via`, `width`, `draw` | curved attack/check line with glow |
| `shatter` | `to`? | current arrow(s) burst into shards (use when the piece flies along it) |
| `mark` | `sq` list, `stagger` | blocked escape square: red tint + small × disc |
| `sweep` | `angle`, `dur` (s), `intensity` | light sweep across the board |
| `flash` | `color` (`white red black`…), `strength`, `tau` (s, 0 = hold), `attack` (beats of build-up) | flash / fade |
| `kick` | `strength` | impact: shake + exposure + chromatic kick (+ sub hit) |
| `isolate` / `unisolate` | `keep` (squares, `"captured"`), `fade`, `for`, `level` | darken board + other pieces for a close-up |
| `dim` | `value`, `fade` | change board dim inside a shot |
| `clear` | `what` (`all` or list of `glows arrows curves badges labels marks sweeps`), `sq` | end overlays |
| `riser` | `dur` (beats) | audio riser ending on the key moment |
| `sfx` | `name` (`mate` …) | explicit sound accent |

### Complete example

A short, complete script (9 s; saved as `scripts2/mini-smothered.json`) — the demo `scripts2/demo-philidor.json` is the full
hand-tuned 36 s version of the same idea:

```json
{
 "id": "mini-smothered",
 "title": "Smothered mate in 1",
 "fen": "6rk/6pp/7N/8/8/8/5PPP/6K1 w - - 0 1",
 "orientation": "white",
 "bpm": 100,
 "seed": 3,
 "shots": [
  {"name": "hook", "dur": 4, "dim": 0.35, "transition": "red",
   "cam": {"keys": [{"t": 0, "at": "h8", "span": 2.4, "rot": -30},
                    {"t": 1, "at": ["h6", "h8"], "pad": 0.8, "rot": -18, "ease": "outCubic"}]},
   "cues": [
    {"at": 0, "do": "glow", "sq": "h8", "color": "red"},
    {"at": 1.2, "do": "label", "sq": "f7", "text": "M1"},
    {"at": 2.0, "do": "arrow", "from": "h6", "to": "f7", "draw": 0.6, "end": "edge"},
    {"at": 2.0, "do": "glow", "sq": "h6", "color": "blue"}
   ]},
  {"name": "the move", "dur": 3, "dim": 0.5, "transition": "cut",
   "cam": {"preset": "impact", "at": ["f7", "h8"], "span": [4.2, 3.0], "rot": [-18, -26]},
   "cues": [
    {"at": 0, "do": "clear", "what": ["labels", "glows"]},
    {"at": 0.1, "do": "shatter"},
    {"at": 0.1, "do": "move", "uci": "h6f7", "dur": 1.0, "kick": 1.2}
   ]},
  {"name": "mate", "dur": 8, "dim": 0.5, "transition": "flash",
   "cam": {"keys": [{"t": 0, "at": ["f7", "h8"], "pad": 0.2, "rot": 30},
                    {"t": 1, "at": ["f7", "h8", "g7"], "pad": 0.7, "rot": 45, "ease": "inOutSine"}],
           "drift": {"rot": 0.6, "zoom": 0}},
   "cues": [
    {"at": 0, "do": "sfx", "name": "mate"},
    {"at": 0, "do": "glow", "sq": "h8", "color": "red", "pulse": 0.15},
    {"at": 0, "do": "glow", "sq": "f7", "color": "green"},
    {"at": 0.2, "do": "badge", "sq": "h8", "kind": "mate"},
    {"at": 1.4, "do": "mark", "sq": ["g8", "g7", "h7"], "stagger": 0.35},
    {"at": 2.6, "do": "sweep", "angle": 40, "dur": 1.6, "intensity": 0.45},
    {"at": 7.0, "do": "flash", "color": "black", "strength": 1.0, "tau": 0, "attack": 1.0}
   ]}
 ]
}
```

## Auto-director

`engine2/director.py` turns a position + move list (or a `content/plan.json` entry) into a
full script: red hook on the target king → wide establish → per hero move a framed shot
(blue "selected" glow, move, red flash + red king + one red curve per checker on checks) →
opponent replies (`forced` badge when it was the only legal move; captures get the knock-away
close-up) → the key move (`!!`: plan `think_moment_ply`, else the first sacrifice) gets the
full treatment (arrow draw-on, engine-verified `M<n>` label, riser, slow-mo flight with
shatter, white flash, teal `!!` hold with light sweep) → mate set-up and the lock-off with
every blocked escape square marked. All 24 plan entries compile and pass the truth check.
Use it as a first cut, then hand-tune timing/rotations (the demo was tuned this way).

## Sound design (no voice, no samples)

All synthesized in `engine2/audio.py`: low D-minor drone that breathes and follows the
tension curve (drops out under the brilliant hold, warms back at the end), a soft heartbeat
sub-pulse on the beat grid up to the key move, camera "air" whooshes derived from the actual
camera speed (so they are frame-synced by construction), piece set-downs, sub-drop impacts on
captures/kicks, reverse pre-swells into every flash, arrow zips, glassy shatter, a riser into
the key move, chimes on badges, and a mate accent (boom + low chord + shimmer), through a
synthetic stereo reverb; normalised to −16 LUFS integrated with a look-ahead true-peak
limiter at −1 dBTP. The levels are verified numerically at render time (printed), not by ear.

## Chess truth

`tools/validate2.py` (also run automatically by `render2.py`) checks: every move legal in the
position reached on screen; each `M<n>` label = Stockfish forced mate in exactly n with a
mating line starting on that square; each red curve/arrow really attacks its target (and
gives check if it ends on a king); `mate` badge only on a checkmated king; `forced` badge
only after the only legal move; blocked-escape marks only on squares next to the mated king
that are occupied by its own pieces or attacked. (It caught a real error in the first demo
draft: `Kh8` after `Nh6+` is *not* forced — `Kf8` is legal, met by `Qf7#` — so it got a
"best" star instead of the forced arrow.)

## Müzikli edit modu / music edit mode

The edit version (`scripts2/demo-philidor-edit.json`) is cut to music: the script stays on a beat
grid, and at render time that grid is mapped onto the **real detected beats** of any song.

### What the reference and research showed
- **Reference 2 audio (measured with librosa plus our onset analysis):**
  - 90.7 BPM (0.662 s per beat, 2.65 s per bar).
  - Drop at **10.73 s**, the start of bar 5: full-band RMS +8 dB, low band +10 dB.
  - Second drop at 21.3 s.
- **Reference 2 picture vs audio:**
  - Before the drop (0–10.7 s): only 2 hard cuts, the camera moves continuously, no flashes.
  - The brilliant `!!` queen lands *on the drop*, with a white flash.
  - After the drop: white flashes in bursts of 3–4, one per beat (10.70 / 11.37 / 12.03 / 12.73 s, then
    15.87 / 16.53 / 17.20, then 21.17 … 24.50), with 2–4 calm beats between bursts. Checks get red flashes.
  - Measured flash onsets sit about 2 frames before the tracked beat (the flash rises into the hit).
- **Web research** (two vendor guides on phonk edits; treat as workflow ideas — no source covers chess edits specifically):
  - phonk / drift-phonk at 120–140 BPM with a clean, separated kick;
  - kick → impact zoom; bass drop → one white flash;
  - lower the trigger density so not every sound flashes;
  - add a photosensitivity warning in the caption (these edits flash by design).

Conventions applied in the edit cut:
1. 130 BPM track; every cut, landing and flash sits on a beat (`sync` cues are checked to ±1 frame).
2. A calm, tense set-up before the drop: continuous camera, few hard cuts, one move per 2–4 beats,
   and every landing visible for ≥ 0.9 s.
3. A slow-motion speed ramp carries the sacrifice into the drop; the queen lands **on the drop**
   with a white flash, a kick, the `!!` badge and a light sweep.
4. A flash burst on the beats after the drop (strength 0.45 → 0.3; the photosensitivity reason is why they stay moderate).
5. Kick = impact zoom/shake on downbeats during the mate lock-off.
6. Mate on a strong downbeat (bar start); the video ends on a beat (the next section's downbeat) with a 60 ms fade.
7. The music leads the mix. Only impact SFX remain (landings, captures, flash swells, shatter, mate accent),
   the music ducks 3 dB under the big hits, and the master is −14 LUFS with true peak ≤ −1 dBTP.

### The original track: `assets2/music/tense-drift_130.wav`
`engine2/music.py` generates it: an original drift-phonk-flavoured instrumental, 130 BPM, F
phrygian, 44.5 s. Everything is synthesized; there are no samples, and the riffs were written for
this project. Parameters: `bpm, root, swing, drive, seed, structure`.

**Structure (bars):**
- intro 4: filtered cowbell motif and pad;
- build 4: kick on 1 and 3, snare roll, riser, filter sweep opening;
- **drop A 8 (at 14.77 s)**: crash + sub boom, distorted gliding 808, swung 16th hats, clap on 2/4, cowbell lead, kick sidechain pumping;
- break 2;
- drop B 4: riff variation;
- end hit.

**Measured:**
- −14.0 LUFS, peak −7.6 dBFS, no clipping;
- spectrum 20–60 / 60–150 / 150–500 / 500–2k Hz = 28 / 29 / 17 / 20 % (reference: 45 / 28 / 12 / 11 %);
- the low end is mono.

`tools/music_stats2.py` prints these numbers; nobody has listened to the track.

```bash
.venv/bin/python -c "from engine2 import music; music.generate('assets2/music/my-track.wav', bpm=128, seed=5)"
```

### How sync works (any audio file)
1. `engine2/musicsync.analyse()`:
   - finds beats with librosa;
   - refines each beat with a comb fit of a local 17-beat grid against a 1.5 ms attack envelope of the low band;
   - smooths the result with a confidence-weighted local linear fit, which keeps tempo drift;
   - extends the grid over the whole file;
   - drop = the first entry into full energy, pinned to the sharpest one-bar step;
   - downbeat phase = the drop beat mod 4.
   - On our generated tracks the beats are within a median of 3 ms (max 13 ms) of the true grid.
2. `beat_map()` picks the song segment so that the script cue marked `"sync": "drop"` lands on the
   song's drop, then delays the music by less than a frame so that beat starts exactly on a video frame.
3. `compile_script(..., beat_time=bm)` places every shot and cue at the song's own beat times
   (durations too); tempo drift is followed, not averaged out.
4. Every cue with `"sync": "beat" | "downbeat" | "drop"` is checked against the beats: the first
   frame showing it must be within ±1 frame of the beat, on a bar start for `downbeat`, and on the
   detected drop beat for `drop`. If not, the render stops.
   - The report is written to `build/style2/sync_<id>_<song>.txt`.
   - `tools/sync_check2.py` runs the same check without rendering.
   - `tools/sync_truth2.py` checks against a known true grid.

### Owner's song: the one command
Put the file in `music_in/`, then run:
```bash
.venv/bin/python tools/render2.py scripts2/demo-philidor-edit.json --music music_in/<song>.mp3
```
- The output goes to `out2/private/`. Both `music_in/` and `out2/private/` are git-ignored, so
  copyrighted audio is never committed.
- Optional flags:
  - `--music-drop <sec>` if the detected drop is wrong;
  - `--music-start <sec>` to choose the segment by hand;
  - `--music-gain <dB>`;
  - `--format vertical` for one format only;
  - `--draft` for a quick preview.
- If the song's drop comes earlier than the script needs (the drop cue is at script beat 28), the
  video starts before the song; the report shows a negative song start. Use `--music-drop` /
  `--music-start`, or shorten the opening shots.
