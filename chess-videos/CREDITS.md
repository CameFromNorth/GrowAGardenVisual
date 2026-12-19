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
