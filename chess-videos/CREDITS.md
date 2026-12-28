# Credits & licenses

| Asset | Path | Source | License |
|---|---|---|---|
| Chess pieces "cburnett" (SVG) | `assets/pieces/cburnett/` | Colin M.L. Burnett, via lichess `public/piece/cburnett` (https://github.com/lichess-org/lila) | GPLv2+ (see lila `COPYING.md`). The SVGs are shipped unmodified; rendered videos only *display* them. Keep this notice if the repo is redistributed. |
| Poppins Bold / SemiBold / ExtraBold | `assets/fonts/` | Indian Type Foundry, via github.com/google/fonts `ofl/poppins` | SIL Open Font License 1.1 (`assets/fonts/OFL.txt`) |
| Presenter avatar (pixel art, all expressions) | `engine/avatar.py` (exported to `assets/avatar/*.png`) | Original, parametric 64×64 pixel art written for this repo. Not derived from the reference video. | Project-owned (CC0 if you want to declare one) |
| Move / capture / countdown tick / success chime | `assets/sounds/*.wav` | Synthesized by `engine/assets.py` (`synth_tock`, `synth_tick`, `synth_success`: damped sines + click) | Project-owned (CC0) |
| Turkish TTS voice "fettah" (default) | `vendor/tts/vits-piper-tr_TR-fettah-medium` (downloaded by `setup.sh`) | Piper voice packaged by k2-fsa/sherpa-onnx (`tts-models` release) | Dataset: CC0 (NabuCasa voice-datasets). Model fine-tuned from Piper's en_US "lessac" checkpoint – the lessac *dataset* license (Blizzard 2011) restricts some uses; **verify before monetized/commercial use**. |
| Turkish TTS voice "fahrettin" (alternative) | `vendor/tts/…fahrettin-medium` | same | same as fettah |
| Turkish TTS voice "dfki" | `vendor/tts/…dfki-medium` | same | Dataset CC BY-NC-SA 4.0 → **non-commercial only, not used by default** |
| Whisper small (ASR, QA only) | `vendor/asr/` | OpenAI Whisper via k2-fsa/sherpa-onnx release | MIT |
| Stockfish 17 (authoring aid only) | `vendor/sf` | official-stockfish | GPLv3 |

Not used (license reasons): lichess "standard" move/capture sounds (listed as non-free
in lila's `COPYING.md`), all CC BY-NC-SA piece sets (maestro, fresca, cardinal, staunty, …),
chess.com assets of any kind, DiceBear art (candidate only — CC0, but rejected for looks).

## Stil 2 (`engine2/`, `scripts2/`, `out2/`)

| Asset | Path | Source | License |
|---|---|---|---|
| Chess pieces (shape) | `assets/pieces/cburnett/` (same files as Stil 1) | Colin M.L. Burnett, via lichess `public/piece/cburnett` | GPLv2+ (lila `COPYING.md`). Stil 2 does **not** modify the SVGs; at render time it rasterises them and applies its own procedural shading (gradient, bevel light, rim occlusion, darker black-piece body, soft drop shadow) in `engine2/sprites.py`. Chosen over the other non-NC lichess sets (merida, chessnut Apache-2.0, celtic/fantasy/spatial MIT, rhosgfx CC0, papercut/totoy CC BY…) because its rounded silhouettes are closest to the reference's soft-shaded set once shaded. |
| PT Serif Regular (the "M1" labels) | `assets2/fonts/PTSerif-Regular.ttf` | ParaType, via github.com/google/fonts `ofl/ptserif` | SIL OFL 1.1 (`assets2/fonts/OFL-PTSerif.txt`) |
| Poppins (badge glyphs, coordinates) | `assets/fonts/` | as in Stil 1 | SIL OFL 1.1 |
| Badges, arrows, glows, label tiles, shards | `engine2/sprites.py`, `engine2/render.py` | Original, generated in code | Project-owned (CC0) |
| All Stil 2 sound (drone, pulse, whooshes, impacts, riser, chimes, mate accent, reverb) | `engine2/audio.py` | Original, synthesized in code — no samples, nothing taken from the reference video | Project-owned (CC0) |

The reference video for Stil 2 was only *studied* (frame stills, motion timing, audio onset
analysis); none of its pixels, piece set (proprietary, chess.com-style) or audio are used.
Not used for Stil 2 (license): every CC BY-NC-SA lichess set, chess.com pieces/sounds.

## Stil 3 (`engine3/`, `scripts3/`, `out3/`)

| Asset | Path | Source | License |
|---|---|---|---|
| Chess pieces "mpchess" (SVG) | `assets3/pieces/mpchess/` | Maxime Chupin (https://github.com/chupinmaxime), via lichess `public/piece/mpchess` (https://github.com/lichess-org/lila) | GPLv3+ (lila `COPYING.md`). The SVGs are shipped unmodified; `engine3/assets.py` recolours them at render time (cool white / near-black fills, a pale outline around black pieces, soft drop shadow). Keep this notice if the repo is redistributed. |
| Gelasio (variable, Regular–Bold) — header title, captions, end-card name, logo wordmark/monogram | `assets3/fonts/Gelasio-VF.ttf` | Eben Sorkin, via github.com/google/fonts `ofl/gelasio` | SIL OFL 1.1 (`assets3/fonts/OFL-Gelasio.txt`) |
| Open Sans (variable) — letter-spaced brand label, topic tags, question card, coordinates, badges | `assets3/fonts/OpenSans-VF.ttf` | The Open Sans Project Authors, via github.com/google/fonts `ofl/opensans` | SIL OFL 1.1 (`assets3/fonts/OFL-OpenSans.txt`) |
| "CX" monogram (thin ring + two serif capitals), brand label, neon lines, glows, bursts, rings, trails, badges, timer dial, heart/bell icons, background clouds | `engine3/assets.py`, `engine3/render.py` | Original, generated in code. The monogram is our own design for the CamefromXegave channel and does not reuse the reference channel's mark. | Project-owned (CC0) |
| Whoosh / swish / rewind / shimmer / pop / bell / boom sounds | `engine3/assets.py` | Original, synthesized in code | Project-owned (CC0) |
| Move / capture / tick sounds | `assets/sounds/` | Stil 1 (synthesized) | Project-owned (CC0) |

The Stil 3 reference reel (`ref3/`, another channel's video) was only *studied* (stills, pixel measurements,
sampled colours, caption timing); none of its pixels, logo, name, texts or voice are used.

## Stil 4 (`engine4/`, `scripts4/`, `out4/`)

| Asset | Path | Source | License |
|---|---|---|---|
| Chess pieces "cburnett" (SVG) | `assets/pieces/cburnett/` (same files as Stil 1/2) | Colin M.L. Burnett, via lichess `public/piece/cburnett` | GPLv2+ (lila `COPYING.md`); shaded at render time by `engine2/sprites.py`, SVGs unmodified |
| Poppins ExtraBold / Bold / SemiBold (captions, pops, badges, eval readout, review card) | `assets/fonts/` | Indian Type Foundry, via github.com/google/fonts `ofl/poppins` | SIL OFL 1.1 |
| Opening list (Book classification) | `assets4/openings/a.tsv … e.tsv` | lichess-org/chess-openings (raw.githubusercontent.com) | CC0 1.0 (public domain dedication, per its README) |
| Move-class badges, label pills, eval bar, ticker, review card, light leaks, background | `engine4/sprites4.py`, `engine4/ui.py`, `engine4/render.py` | Original, generated in code. Uses the familiar colour language of game-review tools, but no chess.com logo, icon, glyph art or wordmark | Project-owned (CC0) |
| Music "queen-drift_140" | `assets4/music/queen-drift_140.wav` | Original, synthesized by `engine2/music.py` (no samples) | Project-owned (CC0) |
| Sound effects | `engine2/audio.py` | Original, synthesized | Project-owned (CC0) |
| Stockfish 17 (classification, truth checks) | `vendor/sf` | official-stockfish | GPLv3 (tool only; not distributed in the videos) |

The game (Réti–Tartakower, Vienna 1910) is a historical fact. Research for Stil 4 was text-only (edit-style
guides, chess.com's public help text on move classification, safe-zone measurements); no third-party video,
audio or image was downloaded or used. The owner's song template (`music_in/`) is used only for the private,
git-ignored render in `out4/private/`.

## Creative song edits (`edits/`)

| Item | Where | Source | Licence |
|---|---|---|---|
| Shrikhand Regular | `edits/disco-king/fonts/` | Jonny Pinhorn, via Google Fonts | SIL OFL 1.1 (`shrikhand-OFL.txt`) |
| Righteous Regular | `edits/disco-king/fonts/` | Brian J. Bonislawsky (Astigmatic), via Google Fonts | SIL OFL 1.1 (`righteous-OFL.txt`) |
| Inter Display (Black Italic, ExtraBold Italic) | `edits/pawn-race/fonts/` | The Inter Project Authors | SIL OFL 1.1 (`OFL-Inter.txt`) |
| Old Standard TT (Regular, Italic, Bold) | `edits/puppet-king/fonts/` | The Old Standard Project Authors | SIL OFL 1.1 (`OFL-OldStandardTT.txt`) |
| Inter Tight | `edits/queen-for-king/fonts/`, also in `edits/dont-speak/fonts/`, `edits/gold-coins/fonts/`, `edits/bishop-at-fifteen/fonts/`, `edits/birthday-queen/fonts/`, `edits/kings-indian-2010/fonts/`, `edits/two-knights-2006/fonts/`, `edits/eight-years/fonts/`, `edits/eleven-years-old/fonts/`, `edits/five-months/fonts/`, `edits/two-kinds/fonts/`, `edits/pride-and-sorrow/fonts/`, `edits/fischer-byrne-1963/`, `edits/kasparov-1999-short/`, `edits/three-ways/fonts/`, `edits/one-move-title/fonts/`, `edits/the-machine-1997/`, `edits/spassky-applauds/`, `edits/polgar-2002/`, `edits/tal-1960/`, `edits/double-blunder-2014/`, `edits/king-hunt-2007/`, `edits/immortal-walk/`, `edits/road-to-mate/`, `edits/king-hunt-2015/`, `edits/rook-f6-1963/`, `edits/king-walk-1991/`, `edits/bishop-h3-1998/`, `edits/bishop-g7-1983/`, `edits/king-hunt-2017/`, `edits/queen-f7-1959/`, `edits/second-queen-2013/`, `edits/three-gifts-2013/` | The Inter Project Authors | SIL OFL 1.1 (licence file in the folder) |
| Atkinson Hyperlegible Next (weight 720) | `edits/blindfold/fonts/` | The Atkinson Hyperlegible Next Project Authors | SIL OFL 1.1 (`OFL-AtkinsonHyperlegibleNext.txt`) |
| Fraunces (variable) | `edits/last-pawn/fonts/` | The Fraunces Project Authors | SIL OFL 1.1 (`OFL-Fraunces.txt`) |
| Saira Condensed Black Italic | `edits/stoppage-time/fonts/`, `edits/players/fonts/` | The Saira Project Authors | SIL OFL 1.1 (`OFL-Saira.txt`) |
| Jersey 20 Regular | `edits/puppet-king/fonts/` | The Soft Type Project Authors | SIL OFL 1.1 (`OFL-Jersey20.txt`) |
| Lilita One | `edits/merry-chessmas/fonts/` | Juan Montoreano | SIL OFL 1.1 |
| League Gothic | `edits/two-fools/fonts/`, `edits/golden-pawn-paper/fonts/`, `edits/shrink-chess/fonts/` | The League Gothic Project Authors | SIL OFL 1.1 |
| Bodoni Moda | `edits/fools-carousel/fonts/` | The Bodoni Moda Project Authors | SIL OFL 1.1 |
| Cormorant | `edits/two-queens/fonts/` | The Cormorant Project Authors | SIL OFL 1.1 |
| Instrument Serif | `edits/glass-heart/fonts/` | The Instrument Serif Project Authors | SIL OFL 1.1 |
| Young Serif | `edits/golden-pawn/fonts/` | The Young Serif Project Authors | SIL OFL 1.1 |
| Caudex | `edits/snow-king/fonts/` | Caudex authors, see `OFL-Caudex.txt` | SIL OFL 1.1 |
| Gloock | `edits/golden-pawn-paper/fonts/`, `edits/pawn-two-looks/fonts/` | see `Gloock-OFL.txt` in the folder | SIL OFL 1.1 |
| Bricolage Grotesque | `edits/pawn-two-looks/fonts/` | see `BricolageGrotesque-OFL.txt` in the folder | SIL OFL 1.1 |
| Human bodies of the players: base mesh, morph targets, skeleton, weights | read from a clone by `edits/players/`, not in the repository | MakeHuman / MPFB assets (makehumancommunity/mpfb2) | CC0 1.0 |
| Recorded movements used as a base for the players | read from a clone by `edits/two-guns/`, not in the repository | CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu, created with funding from NSF EIA-0196217), BVH conversion by Bruce Hahne | free for use, the raw data may not be resold |
| Heads, kit, pistols and ink renderer of the players | `edits/players/` | Original, generated in code | Project-owned |
| Photo-real chess pieces | `edits/photo_set/` | Original models, generated in code; rendered with Mitsuba 3 (BSD) and Intel Open Image Denoise (Apache 2.0) | Project-owned |
| Pixel font, sprites and stage; handwriting, pencil and paper; dance floor and lit pieces; road, cars and HUD | each edit's own folder | Original, generated in code | Project-owned |

The owner's songs (`music_in/`) are used only in the private, git-ignored renders in `edits/private/`.
