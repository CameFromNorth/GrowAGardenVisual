# chess-videos — narrated vertical chess lessons from a JSON script

Turns `scripts/<id>.json` into `out/<id>.mp4`: a 1080×1920 / 30 fps Short with an
animated chess board (lichess-style "cburnett" pieces on a warm wooden board), a
talking pixel-art presenter in the top-left, a speech-bubble caption, Turkish TTS
narration, move sounds, arrows, highlights and move-quality badges.

```
setup.sh                    venv + vendor downloads (TTS voices, stockfish; --asr for Whisper)
engine/                     the renderer (python package)
  layout.py                 geometry + colours (measured from the reference Short)
  script.py                 schema checks + timeline builder (python-chess for all board logic)
  render.py                 frame renderer -> ffmpeg pipe
  audio.py                  voice track, mouth envelope, sfx, loudness (-14 LUFS)
  tts.py                    TTS backends (Piper via sherpa-onnx) + cache
  captions.py               bubble text fitting   assets.py  pieces/fonts/avatar/sounds
tools/render.py             render a script (full / --draft / --frames)
tools/validate.py           strict pre-render check (run this first!)
tools/asr_check.py          pronunciation check: TTS -> Whisper -> intended vs heard, per beat
tools/contact_sheet.py      QA grids of a rendered mp4 -> build/sheets/ (--beats: one frame per beat)
tools/selftest.py           regression tests of the timeline/renderer rules (run after engine edits)
tools/compare.py            reference frame vs our frame side by side
tools/voice_eval.py         TTS voice comparison with Whisper ASR round-trip
tools/make_avatar.py        exports assets/avatar/*.png + build/avatar_candidates.png (art lives in engine/avatar.py)
scripts/00-demo.json        demo that exercises every feature
assets/                     pieces (cburnett SVG), Poppins, avatar, sounds  — see CREDITS.md
```

## Quick start

```bash
./setup.sh                                           # once
.venv/bin/python tools/validate.py scripts/00-demo.json -v
.venv/bin/python tools/render.py scripts/00-demo.json --draft     # ~10 s, 540x960@15fps preview
.venv/bin/python tools/render.py scripts/00-demo.json             # final: out/00-demo.mp4
.venv/bin/python tools/render.py scripts/00-demo.json --frames beats   # one PNG per beat -> build/frames/
.venv/bin/python tools/render.py scripts/00-demo.json --frames 3.2,7.5 # stills at given seconds
.venv/bin/python tools/contact_sheet.py out/00-demo.mp4 --crop-top     # build/sheets/00-demo_01.jpg …
.venv/bin/python tools/contact_sheet.py out/00-demo.mp4 --beats scripts/00-demo.json --crop-top  # 1 frame near the end of each beat, labelled "b<i> m:ss"
```

Render speed on 4 cores: ≈ 30–45 s wall per minute of 1080p video (TTS is cached in
`build/tts_cache/`, so re-renders after visual edits skip synthesis). Output is
H.264 CRF 18 yuv420p + AAC 160k, faststart; a 40 s video is ≈ 2 MB.

## Script format

One JSON file per video, `scripts/<id>.json`, UTF-8. Complete example:

```json
{
  "id": "01-arka-yatay",
  "title": "Arka Yatay Tuzağı",
  "description": "Siyah piyon kaparken arka yatayı unutuyor…",
  "hashtags": ["#satranç", "#shorts"],
  "orientation": "white",
  "start_fen": "2r1r1k1/p4ppp/1q6/8/Q7/5B1P/PP3PP1/4R1K1 b - - 0 1",
  "voice": {"voice": "fettah", "speed": 1.1},
  "beats": [
    { "caption": "SİYAH OYNAR. AMA DİKKAT, BEYAZIN BİR TEHDİDİ VAR!",
      "say": "Siyah oynar. Ama dikkat, beyazın bir tehdidi var!",
      "actions": [
        {"type": "arrow", "from": "e1", "to": "e8", "color": "red", "at": 0.35},
        {"type": "arrow", "from": "a4", "to": "e8", "color": "red"},
        {"type": "highlight", "squares": ["e8"], "color": "red"}
      ] },
    { "caption": "Vxb2??", "say": "Ve vezir, be ikideki piyonu alıyor!",
      "actions": [ {"type": "move", "uci": "b6b2", "badge": "blunder"} ] },
    { "caption": "ŞİMDİ BEYAZ NE OYNAMALI?", "say": "Şimdi beyaz ne oynamalı?" },
    { "caption": "", "say": "", "expression": "thinking", "actions": [ {"type": "countdown", "seconds": 3} ] },
    { "caption": "Kxe8+!!", "say": "Kale, e sekizdeki kaleyi alır. Şah!",
      "actions": [ {"type": "move", "uci": "e1e8", "badge": "brilliant"} ] },
    { "caption": "SİYAH GERİ ALMAK ZORUNDA.", "say": "Siyah geri almak zorunda.",
      "actions": [ {"type": "move", "uci": "c8e8", "at": 0.25} ] },
    { "caption": "Vxe8# VE MAT!", "say": "Vezir e sekizi alır ve mat!", "expression": "happy",
      "actions": [ {"type": "move", "uci": "a4e8", "badge": "mate"},
                   {"type": "sound", "name": "success"} ] },
    { "caption": "PEKİ SİYAH NE OYNAMALIYDI?", "say": "Peki siyah ne oynamalıydı? Geri dönelim.",
      "actions": [ {"type": "set_position", "at": 0.5,
                    "fen": "2r1r1k1/p4ppp/1q6/8/Q7/5B1P/PP3PP1/4R1K1 b - - 0 1"} ] },
    { "caption": "ARKA YATAYI ASLA UNUTMA!", "say": "Arka yatayı asla unutma!", "expression": "wink", "hold": 0.6 }
  ]
}
```

### Top level

| key | req | meaning |
|---|---|---|
| `id` | yes | lowercase `[a-z0-9_-]`, should equal the file name; output is `out/<id>.mp4` |
| `start_fen` | yes | starting position (side to move matters: moves are checked for legality) |
| `beats` | yes | list of beats (below) |
| `orientation` | no | `"white"` (default, white at the bottom) or `"black"` |
| `title`, `description`, `hashtags` | no | upload metadata (not rendered); validator warns if missing |
| `voice` | no | TTS override: `"fettah"` or `{"backend":"piper","voice":"fettah","speed":1.1,"pitch":0,"tempo":1.0}`; `"none"` = no narration in the audio (see "No-voice renders") |
| `caption_pop` | no | `false` (default) = captions switch with a hard cut like the reference; `true` = quick 0.16 s pop/fade-in |
| `notes` | no | free text, ignored |

### Beat

A beat = one caption on screen + one spoken sentence (+ the board actions that go with it).

| key | default | meaning |
|---|---|---|
| `caption` | `""` | bubble text, rendered verbatim (style rules below). `""` keeps the previous caption on screen (useful for countdown beats). |
| `say` | `""` | what the voice says (Turkish, notation spelled out — see pronunciation guide). Empty = silent beat of 1.3 s (plus actions). |
| `expression` | `"neutral"` | avatar face for the whole beat: `neutral` (friendly; lets the automatic reactions below play), `happy` (big smile, closed arc eyes), `wink`, `surprised` (brows high, eyes wide, small "o" mouth — hooks, "ama dikkat!"), `thinking` (one brow up, eyes up/aside, mouth pressed — questions), `smirk` (one-sided smile, one brow up — strong moves), `wince` (brows up-and-together, squeezed eyes, grimace — blunders), `worried` (slanted brows, small mouth — threats against us). Any value other than `neutral` overrides the automatic reactions for that beat. |
| `actions` | `[]` | board actions, executed in list order |
| `hold` | 0 | extra seconds of silence appended to the beat |
| `min_duration` | 0 | the beat lasts at least this many seconds |

**Beat duration** = lead (0.35 s first beat, 0.10 s otherwise) + speech length + 0.38 s pause,
extended automatically if actions need more time (moves, countdown, set_position), plus `hold`.
The mouth moves with the voice amplitude; blinks, glances and reactions are automatic (see "Presenter avatar").

### Actions

| type | keys | effect |
|---|---|---|
| `move` | `uci` **or** `san`; optional `badge`, `badge_delay`, `at`, `keep`, `force`, `sound` | Piece slides (0.30 s, ease-in-out). Must be legal for the side to move in the current position. Captured piece disappears when the mover arrives; castling moves the rook too (give castling as king move `e1g1`/`e1c1`/`e8g8`/`e8c8`); en passant and promotion (`e7e8q`, promotion piece defaults to queen) are handled. On start it **clears arrows, highlights and badges** (unless `"keep": true`) and replaces the last-move highlight. A move that gives check auto-highlights the checked king in red. `badge` pops on the destination square when the piece lands (`badge_delay`: extra seconds before it pops, default 0). `force: true` lets the side that is *not* to move play (a null move is inserted) — for "if it were white's move again…" demonstrations. `sound: false` mutes the move sound. `san` uses English letters (`Nf3`, `exd5`, `O-O`). |
| `arrow` | `from`, `to`, `color` (`red` default, `yellow`, `orange`, `green`, `blue`), `at` | translucent arrow, fades in. red = threats/attacks, yellow/orange = ideas/candidate moves, green = good move/escape. Straight arrows only (knight moves too). |
| `highlight` | `squares` (list), `color` (`yellow` default, `red`, `green`, `blue`, `check`), `at` | tinted squares, fade in |
| `badge` | `square`, `kind`, `badge_delay`, `at` | stand-alone badge on any square (`badge_delay` = extra seconds after the action time, default 0) |
| `clear` | `what` = `all` (default) / `arrows` / `highlights` / `badges` / `lastmove` (also drops the check tint) / `check` (only the red check tint), `at` | fades the chosen overlays out. The check tint is also dropped automatically by the next move and by any `set_position`. |
| `set_position` | `fen`, optional `last_move` (uci, highlighted), `fade`, `at` | jump to another position (variations, "let's go back"). Hard cut by default, like the reference; `"fade": true` = 0.25 s cross-fade. Clears every overlay. Later moves are checked from this FEN. |
| `countdown` | `seconds` (1–9, default 3), `tick` (default `true`), `at` | the bubble shows a big 3→2→1 with a depleting amber ring ("pause and think"), with a soft tick each second (`"tick": false` mutes it). Starts after the beat's speech; the beat is lengthened to fit. |
| `sound` | `name` = `success` / `move` / `capture` / `tick`, `at` | plays a sound effect at the cursor time. `success` is a short soft two-note chime, meant for mate / puzzle-solved beats (put it right after the mating move). All effects sit well under the voice. |

Badge kinds: `great` (green "!"), `brilliant` (teal "!!"), `best` / `good` (green ✓),
`mate` (red "#"), `mistake` (orange "?"), `inaccuracy` (yellow "?!"), `blunder` (red "??").

**Timing (`at`)** — optional, a fraction 0..1 of the beat's speech duration (0 = when the
voice starts, 0.5 = halfway through the sentence, 1 = when it ends). Without `at`:

* the first move of a beat starts with the voice; further moves in the same beat follow
  one after another, spaced evenly over the sentence (at least 0.55 s apart);
* arrows / highlights / badges / clear appear at the "cursor": right when the previous
  move in the list has landed (or at the start of the beat if there is none);
* an action with `at` moves the cursor, so actions after it follow from there;
* list order is respected: nothing listed after a move happens before that move has landed
  (an `at` that points earlier is pushed to the landing time);
* **minimum visibility (0.8 s)**: every arrow / highlight / badge is visible at least 0.8 s
  inside its beat — the beat is lengthened if needed; a following move or `clear` *without*
  `at` in the same beat waits until the previous annotation has been visible 0.8 s
  (so `[arrow, move]` shows the arrow, then plays the move; `[arrow A, clear, arrow B]` shows A, then B).
  An explicit `at` is obeyed as written (you can still make something brief on purpose).

**Persistence** — arrows and highlights stay on screen across beats until a `clear`, the
next `move` (unless `keep`) or a `set_position`. Badges stay until a `clear`, a
`set_position`, the first move of a *later* beat (unless `keep`), or a move from/onto the
badge's square — so with several moves in one beat every move keeps its badge until the
beat ends. The last-move highlight stays until the next move / `set_position` / `clear lastmove`.

## Caption style rules

* Turkish UPPERCASE with correct dotted capitals: `İ` (not `I`) for i — `ŞİMDİ`, `BİR`; `I` for ı — `ALTINDA`.
* Notation tokens stay in mixed case, with Turkish piece letters: Ş (şah), V (vezir), K (kale), F (fil), A (at); pawns
  have no letter. Examples: `Kd5!`, `Şb4`, `Vxe8#`, `Fg5`, `Ac3`, `b5`, `a6'daki`, `exd5`, `O-O`.
* Captions change with a hard cut at each beat start (set `"caption_pop": true` at top level for a pop-in).
* Keep it short: 1–3 lines, ideally ≤ 45 characters; the validator warns when the text needs a font smaller
  than 34 px and fails when it doesn't fit at 30 px. A `\n` forces a line break.
* End with the punctuation the narrator uses (`.`, `?`, `!`, `:`); the move token alone (`Kd5!`) is a strong beat.
* One idea per beat; the caption may be shorter than `say` (it's a headline, not a transcript).

## Pronunciation guide for `say`

The validator rejects digits, square names (`e4`), `x`, `+`, `#`, `=` and `O-O` in `say`. Spell them out:

| notation | say |
|---|---|
| pieces K Q R B N | **Şah, Vezir, Kale, Fil, At**; pawn = **piyon** |
| files a b c d e f g h | **a, be, ce, de, e, fe, ge, he** |
| ranks 1–8 | **bir, iki, üç, dört, beş, altı, yedi, sekiz** |
| `Kd5` | "Kale de beş" |
| `Vxe8` (capture) | "Vezir e sekizi alır" (accusative suffix on the number: biri, ikiyi, üçü, dördü, beşi, altıyı, yediyi, sekizi) |
| `Şh2` (move to) | "Şah he ikiye" / "Şah he ikiye gider/kaçar" (dative: bire, ikiye, üçe, dörde, beşe, altıya, yediye, sekize) |
| `+` | "şah" ("Kale e sekizi alır, şah!") |
| `#` | "mat" |
| `O-O` / `O-O-O` | "kısa rok" / "uzun rok" |
| `e8=V` | "e sekizde vezire terfi" |
| `!`, `?` | don't read them; put the feeling into the words ("Harika bir hamle!", "Bu bir hata.") |
| `zugzwang` | "zugzwang" is read acceptably; never use the apostrophe form in `say` |

Tips (from the Whisper round-trip, see below): prefer full words around a square name
(`"Kale e sekizi alır"` is recognised verbatim, a bare `"e dört."` is not); don't start a beat with a
lone square name; end sentences with punctuation — it produces natural pauses.

## Presenter avatar (automatic acting)

The presenter is parametric pixel art (`engine/avatar.py`, 64×64 grid, nearest-neighbour ×3 into the
182 px tile). `engine/director.py` plans his face for every frame — no script changes needed:

* **Reactions** (only in beats whose `expression` is absent or `neutral`):
  `brilliant` badge → surprised (~0.9 s) then smirk · `great`/`best`/`good` → smirk ·
  `mistake`/`blunder`/`inaccuracy` → wince · `mate` badge or `{"type":"sound","name":"success"}` → happy ·
  countdown → thinking (eyes up) · a check against the narrator's side (the side at the bottom, i.e.
  `orientation`) → worried. A reaction starts with its trigger and lasts until the end of the beat
  (at least 1.6 s; 2 s for happy), the most recent trigger wins.
* **Gaze**: he glances down at the board from just before each move until ~0.45 s after it lands (and after a
  position jump), then looks back at the viewer; consecutive moves < 1.2 s apart are one long glance.
* **Calm motion**: every expression is held ≥ 0.7 s; expression/gaze changes cross-fade through 2 in-between
  frames (~67 ms); gaze is held ≥ 0.5 s; blinks every 3–5 s and never within 0.5 s of a change; the mouth has
  3 shapes (closed / half / open), each held ≥ 0.16 s (≤ ~6 changes per second) and closes fully in pauses;
  no head movement. All of this is covered by `tools/selftest.py`.

`tools/make_avatar.py` writes `build/avatar_candidates.png` (all expressions at tile and phone size, talk /
blink / gaze variants, and a real 8-frame transition).

## No-voice renders (owner records the narration)

`tools/render.py scripts/<id>.json --no-voice` (or top-level `"voice": "none"` in the script) renders the
video **with exactly the same timing** — beat lengths still come from the cached TTS of `say`, so each caption
keeps the slot the voice would have had and the owner can read the captions aloud over it — but the
narration is left out of the audio. The move / capture / tick / success effects stay at the same absolute
level they have in the voiced mix (≈ −41 LUFS integrated on their own, peaks ≈ −20 dBFS); they are not
boosted. The mouth still animates from the (muted) speech envelope.

## Voice / TTS

Default: local Piper voice **`fettah`** (Turkish male, medium quality) through sherpa-onnx,
speed 1.1 (~16 characters/s, a lively explainer pace close to the reference). Every beat's
`say` is synthesized once and cached in `build/tts_cache/` keyed by (backend, voice, speed, text).
Leading/trailing silence is trimmed; the mix is normalised to −14 LUFS (integrated) with
peaks ≤ −1 dBFS, move sounds sit ~17 dB under the voice.

**Swapping the TTS provider**: implement a subclass of `engine.tts.TTSBackend` with
`_synth_to(text, path)` writing a mono WAV (any sample rate), register it in
`engine.tts.BACKENDS`, and select it per script (`"voice": {"backend": "mybackend", "voice": "x"}`)
or for a run (`--voice/--speed` on `tools/render.py` for the Piper voices). Everything else
(timing, mouth animation, loudness) adapts automatically on the next render.
Bump `TTSBackend.CACHE_VERSION` when you change post-processing so the cache refreshes.

**Deeper / more serious voice**: the Piper backend takes `pitch` (semitones; formants follow, i.e. a
bigger, darker voice) and `tempo` (time-stretch after synthesis, < 1 = slower), applied with ffmpeg's
rubberband filter: `"voice": {"voice": "fettah", "speed": 1.02, "pitch": -3, "tempo": 0.97}` or
`tools/render.py … --speed 1.02 --pitch -3 --tempo 0.97`. Beat timing follows the real length of the processed
audio (it is cached under its own key). `asr_check.py` accepts the same `--speed/--pitch/--tempo` flags;
at −3 semitones the demo-quality round trip stays at ≈ 0.88 mean similarity (same as the normal voice).

`tools/voice_eval.py` re-runs the objective voice comparison (clipping, silences, Whisper
word/character error rate; needs `./setup.sh --asr`).

### Pronunciation check (`tools/asr_check.py`)

```bash
.venv/bin/python tools/asr_check.py scripts/<id>.json            # all beats
.venv/bin/python tools/asr_check.py scripts/<id>.json --beats 3,7 --threshold 0.85
.venv/bin/python tools/asr_check.py scripts/<id>.json --retake 4   # re-roll flagged lines, keep best take
```
The voice is stochastic (each synthesis differs slightly). The first take of a line is
cached and reused by every later render/check; `--retake N` re-synthesizes lines below the
threshold up to N times and installs the best-scoring take in the cache, i.e. exactly the
audio the next render uses. Run it *before* the final render. If you delete
`build/tts_cache/`, re-run the check.
Synthesizes each `say` line (cached, same files the render uses), transcribes it with
Whisper small and prints intended vs heard text with a similarity score
(1 − character error rate, after spelling out digits/squares so "E8" = "e sekiz").
Lines below the threshold are marked `<<`; "(first word misheard)" flags the known
weakness of this voice on sentence-initial words — Whisper heard "Siyah" at the start of a
beat as "Tiyah"/"Ziya". Fixes that worked in the demo: put a short word or comma
before it ("Ama siyah, …", "Peki, siyah …"), add context around square names
("Kale, e sekizdeki kaleyi alır."), avoid very short lines. Whisper is itself imperfect on
2–3-word lines, so lines of ≤ 3 words use a softer threshold (`--short-threshold`, default 0.55)
and are marked `~~ … (short-line, low confidence)` instead of failing. Aim for every normal line ≥ 0.85.

## Running several renders at once (shared 4-core machine)

Everything is safe to run concurrently: each render works in its own temp dir under
`build/work/`, the mp4 is written as `out/.<id>.<pid>.partial.mp4` and atomically renamed,
and TTS cache / sound files are written to unique temp names and atomically renamed.
Recommended when more than one agent renders: limit threads and lower priority —

```bash
CHESS_TTS_THREADS=1 nice -n 10 .venv/bin/python tools/render.py scripts/<id>.json --threads 2
```
(`--threads` or `CHESS_RENDER_THREADS` caps x264; frame drawing is single-threaded. A 1080p
minute takes ≈ 45 s alone, ≈ 1.5–2 min with 2 threads while others run.) `asr_check.py`
uses 2 threads (`CHESS_ASR_THREADS`) and ~0.6 GB RAM per process.

## Engine regression tests

`.venv/bin/python tools/selftest.py` builds timelines for tricky beats (clear + new arrow,
arrows after multi-move sequences, `[arrow, move]`, `[arrow, clear, arrow]`, badges with several
moves per beat, `clear check`, `badge_delay`, out-of-order `at`) and asserts what is visible at
given times — including whether the arrow pixels are really on the rendered frame. Run it after
any engine change.

## QA checklist for new scripts

1. `tools/validate.py scripts/<id>.json -v` → 0 errors (fix warnings too).
   Then `tools/asr_check.py scripts/<id>.json --retake 4` → reword lines still marked `<<`.
2. `tools/render.py scripts/<id>.json --frames beats` → look at the PNGs (are arrows where you expect?).
3. `tools/render.py scripts/<id>.json` then `tools/contact_sheet.py out/<id>.mp4 --beats scripts/<id>.json --crop-top`.
4. Check the chess with Stockfish if in doubt: `vendor/sf` (UCI).
