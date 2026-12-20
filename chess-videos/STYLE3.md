# Stil 3 — "lab" look (CamefromXegave)

Dark-navy night background, letter-spaced `CAMEFROMXEGAVE` label + big serif title + hairline divider
+ "CX" monogram; centred board (mpchess pieces, slate/blue-grey squares); under the board a small
topic tag and one serif caption sentence with gold key words. Annotations are thin neon lines
(pink = threat, blue = defence, gold = target), glowing squares, light bursts, capture flash + rings,
move trails (cyan rails; white-gold streak for captures) and a fading ghost where a piece came from.
A hook (a later moment) opens the video, then a rewind glitch + ◀◀ "En başından bakalım". End card:
channel name + heart that fills pink + bell that rings. No avatar.

```
engine3/            style.py (measured layout + colours)  assets.py (fonts, piece sprites, logo, SFX)
                    script.py (schema + timeline)  captions.py  render.py  audio.py  validate.py  pipeline.py
tools/render3.py    validate + render (refuses on validation errors)
tools/validate3.py  schema, legality, line truth, Stockfish-checked claims, caption timing
tools/convert1to3.py  Stil 1 script -> Stil 3 first draft
tools/sheet3.py     contact sheets (1 frame/s) -> build/style3/sheets/
tools/compare3.py   reference vs ours side by side -> build/style3/compare_*.png
scripts3/           Stil 3 scripts      out3/  renders      assets3/  pieces + fonts (see CREDITS.md)
```

## Commands

```bash
.venv/bin/python tools/convert1to3.py scripts/12-fil-tuzagi.json        # draft -> scripts3/12-fil-tuzagi.json
.venv/bin/python tools/validate3.py scripts3/<id>.json -v               # 0 errors before rendering
.venv/bin/python tools/render3.py scripts3/<id>.json --frames beats     # stills -> build/style3/frames/
.venv/bin/python tools/render3.py scripts3/<id>.json --draft            # 540x960@15, a few seconds
.venv/bin/python tools/render3.py scripts3/<id>.json                    # out3/<id>.mp4 (no voice, SFX only)
.venv/bin/python tools/render3.py scripts3/<id>.json --voice            # with Piper TTS narration
.venv/bin/python tools/sheet3.py out3/<id>.mp4
```
Output: 1080x1920, 30 fps, H.264 CRF 20 (preset medium), yuv420p, AAC 160k, faststart.
Audio: by default **no voice** — timing still comes from the cached TTS of every `say` (same cache and
rule as Stil 1 `--no-voice`), the owner records his voice over it; SFX bed normalised to −24 LUFS.
`--voice`: voice at −14 LUFS + the same SFX. Speed: ≈ 80 fps at 1080p on 4 cores (4 parallel segments,
1 x264 thread each); a 70 s video renders in ≈ 30 s. With other jobs running use `--workers 2`.

## Script format (superset of Stil 1)

Top level: `id`, `start_fen`, `beats` (required); `orientation`, `title`/`description`/`hashtags`
(metadata), `voice`, `notes`, and new:

| key | meaning |
|---|---|
| `header` | header title (default: `title` before the first `:`) |
| `hook` | `{"fen", "last_move"?, "title"?, "beats": [...]}` — shown first, on `fen` (usually the position just before the punchline); then the video rewinds automatically to `start_fen` at the start of `beats[0]` (glitch + ◀◀ + whoosh) and the header switches to `header` |
| `end_card` | `true` (default) / `false` / `{"duration": 3.6}` |

Beat: `caption`, `say`, `actions`, `hold`, `min_duration` (as Stil 1; `expression` is ignored) and:

| key | meaning |
|---|---|
| `tag` | small caps topic tag above the caption ("PİYON ÇATALI", "MAT", "AYNI TUZAK"); per beat, not inherited |
| `highlight` | list of exact substrings of the caption drawn in gold |
| `title` | change the header title from this beat on |
| `dim` | `true`: the caption greys out in the last 0.5 s (before a "…" continuation) |
| `verify` | Stockfish check(s) backing a claim, see below |

Captions are **sentence case** (not Stil 1 caps), one sentence, ≤ 2 lines (3 allowed). `'` is set as ’.
`""` keeps the previous caption. Each caption stays ≥ max(1.6 s, 0.3 s × words) — the beat is lengthened.

Actions (`at` = fraction of the beat's speech, same timing rules as Stil 1):

| type | keys | effect |
|---|---|---|
| `move` | `uci`/`san`, `badge`, `burst` (true or colour), `trail` (default true), `ghost` (default true), `keep`, `force`, `sound`, `at` | path draws, piece follows it (knights along an L), lands with a tock; captures get a white-gold streak, flash and two rings; `badge: "mate"` sits on the mated king |
| `line` | `from`, `to`, `color` = `threat` \| `defend` \| `target`, `grow` | neon line drawn from `from`, end square glows in the same colour |
| `glow` | `square` or `squares`, `color` = threat \| defend \| target \| check | glowing square(s) |
| `burst` | `square`, `color` (target) | radial light + lens streak + ring (1.4 s) |
| `card` | `text`, `tag` | question card for the rest of the beat: corner brackets around the board, timer dial instead of the logo, sans text typed word by word ("Vezirine saldıralım, değil mi?") |
| `ghost` | `square`, `piece` (`N`, `n`…) | translucent piece (where it was / could go) until cleared |
| `badge` | `square`, `kind` | Stil 1 badge kinds, drawn as small framed glyphs |
| `clear` | `what` = all \| lines \| glows \| badges \| ghosts \| lastmove \| check | |
| `set_position` | `fen`, `last_move`, `style` = cut \| fade \| rewind | jump to another position |
| `rewind` | `fen`, `last_move` | = set_position with the rewind glitch ("Bir de bu yola bakalım") |
| `countdown` | `seconds`, `tick` | timer dial + brackets |
| `sound` | `name` | move capture tick success whoosh swish rewind shimmer pop bell boom |
| `arrow`, `highlight` | Stil 1 | accepted as aliases (red→threat, green/blue→defend, yellow/orange→target) |

Lines and glows persist until the next move (unless `keep`), a `clear` or a position jump.

## Chess truth (tools/validate3.py — render3 refuses on errors)

* every move legal (python-chess);
* `line threat`: the piece on `from` really attacks `to` (`to` empty or enemy);
  `line defend`: it attacks `to` and `to` is an own piece or an empty square it guards;
  `line target`: same rank/file/diagonal or a knight jump;
* claims: caption/tag/say saying mate (`mat…`) or a result (`kazan…`, `bizim`, `zorunda`, `tek hamle`,
  `çaresiz`, `kaçış yok`, `kaybed…`, `bedava`) must be true on the board in that beat (a checkmate happens)
  or be backed by `verify`; a caption/tag saying check (`şah!`, `şah çek`, tag `ŞAH`) needs a check in the beat.
  `verify` (object or list; position = beat `"at": "start"|"end"` (default end) or `"fen"`):
  `{"mate_in": N}`, `{"threat_mate": N}`, `{"best": "Nd4", "unique_margin": 2.0}`,
  `{"eval_min": 2.0, "for": "black"}` — Stockfish depth 20, 1 thread, cached in `build/style3/sf_cache.json`.

## Converting a Stil 1 script

`tools/convert1to3.py` writes a draft and lists what is left: it sentence-cases captions (keeps notation,
borrows name casing from `say`), turns an early "baştan başlayalım" jump into the `hook`, maps arrows/highlights
to lines/glows and downgrades lines that are not literally attacks/defences, merges the "ne yaparsın?" +
countdown pair into a card with the dial, adds tags from badges/keywords and highlights the punchline words.
Then polish by hand: shorten captions to one spoken sentence, replace notation-heavy captions with prose
("Öbür at d4'e sıçrıyor."), add `verify` blocks for every TODO, pick tags, add bursts on key moves.
Example of a finished script: `scripts3/demo-sibirya.json`.
