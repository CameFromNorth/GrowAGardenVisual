# Audio tools (owner: audio lead)

Everything here is synthesized by us: Kokoro TTS voices, numpy SFX and numpy music. Nothing is sampled from the reference.
Model files are downloaded on first use to `$AC_SCRATCH/models` (the default is the session scratchpad) and stay out of git.
Python deps: `pip install numpy scipy soundfile librosa pyloudnorm praat-parselmouth kokoro-onnx onnx onnxruntime faster-whisper kaldi-native-fbank matplotlib`. You also need `ffmpeg`.

## Run
```bash
tools/make_audio.sh            # everything, with whisper checks (~2 min)
tools/make_audio.sh --no-whisper

# or step by step
python3 tools/build_audio.py   # story/script.json -> build/lines/<id>.wav, build/narration.wav, build/timeline.json
python3 tools/sfx.py           # timeline.sfx cue list -> build/sfx.wav     (--demo: every sound -> build/sfx_demo/)
python3 tools/music.py         # bed + original outro -> build/music.wav (uses music_in/outro.* if present)
python3 tools/mix.py           # -> build/mix.wav (48k/24-bit, -14 LUFS, <= -1 dBTP), build/mix.m4a, build/mix_report.json
python3 tools/audition.py      # voice audition -> build/audition/*.wav + audio/AUDITION.md
python3 tools/verify_timing.py # engine word times vs CTC forced alignment
```
To lay the mix on a picture render (the video stream is copied and the mix is the only audio):
```bash
ffmpeg -y -i render.mp4 -i build/mix.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -ar 48000 -shortest -movflags +faststart out.mp4
```
`render/mux.js` re-mixes narration, music and SFX itself and applies its own loudnorm. Prefer `build/mix.wav`: it is already balanced, ducked and mastered.

## Files we own
| file | what |
|---|---|
| `audio/voices.json` | Casting per character: Kokoro voice, speed and speed range, PSOLA pitch / range / formant, EQ |
| `audio/line_overrides.json` | Per line id: `tts_text` (same caption words; may differ in punctuation, use `" / "` hard splits, or add extra trailing words that are synthesized and then cut), `anchors` {word: abs time}, `emphasis`, `fill`, `speed_range`, `max_stretch`, `split_gap`, `gain_db`, `voice` (a voices.json variant, e.g. `claude_aside`, which uses `"base"` to inherit from another voice), `beat` [words] (each word's p-centre, its onset + 40 ms, is snapped to the nearest grid eighth if that moves it by at most `beat_max`, default 0.11 s, and the line still ends in its window) |
| `audio/sfx_cues.json` | SFX cue sheet |
| `audio/music_opts.json` | Music grid, stops, dips, levels, and owner-song options |
| `audio/sfxlib.py`, `audio/music.py`, `audio/synth.py`, `audio/instruments.py` | Synth code |
| `tools/voice.py` | TTS and timing engine: `synth_line`, `fit_line`, `warp_line` |
| `tools/align.py` | wav2vec2 CTC forced aligner, used for verification and as a fallback |

## Word timing
Word times come from the TTS engine itself. The Kokoro ONNX graph is patched to also output its duration predictor, which gives 25 ms frames per phoneme. Phoneme groups are mapped to the caption words. The engine's constant 30 ms lag is corrected, and the last word's end is clipped to the audio energy. If the mapping fails, CTC alignment is used instead.

Checked against an independent wav2vec2 CTC alignment on processed output from all 7 voices (307 words):
- start error median 0 ms, MAE 14 ms, p95 39 ms;
- the outliers are clip-initial words, where CTC is known to be late (the energy onset agrees with the engine within ±34 ms), and vowel-initial words after a linking consonant ("running‿out").

PSOLA fitting and warping scale the word times exactly.

## Fitting (build_audio.py)
Each line must sit inside its window `[start, end]`. The first word starts at `start`, and the last word ends by `end − 0.05`.
1. Natural read at the character's calibrated speed.
2. If it is too long: search the Kokoro speed within `speed_range`, then apply a PSOLA micro-stretch of at most `max_stretch` (10 % by default).
3. If it is much shorter than the window (less than `fill` = 80 %): slow it toward `fill`.
4. `anchors` and `word_starts`: piecewise PSOLA (×0.72–1.18) plus inserted pauses, so that the chosen words start exactly on time.

Lines that cannot fit, overlaps and bad whisper transcripts are listed in `timeline.problems`. With `--strict` the exit code is 2.

## build/timeline.json (version 2)
```jsonc
{
 "version": 2, "fps": 30, "width": 1080, "height": 1920, "duration": 51.467,
 "shots": [ {                       // every shot of story/script.json, boundaries unchanged
   "id": "s05", "start": 2.133, "end": 3.533, "type": "board", "owner": "2d", "what": "...",   // verbatim
   "section": "dialogue" | "outro",
   "caption": "word" | "outro_captions",       // caption style for this shot
   "speaker": "narrator" | null,               // who speaks first in this shot
   "line": "text of lines starting in this shot", "lines": ["n2"],
   "words": [ {"w":"One","start":2.067,"end":2.19,"speaker":"narrator","line":"n2","shot":"s05"} ],  // words whose START is in this shot
   "sfx":   [ {"t":2.2,"name":"error","gain":-14} ]  // cues inside this shot
 } ],
 "lines": [ {"id":"n1","speaker":"narrator","text":"...","window":[0,2.067],"start":0.003,"end":2.02,
             "clip_start":-0.03,           // where build/lines/n1.wav starts on the timeline
             "words":[...], "fit":{"mode":"natural|compress|fill","speed":1.31,"stretch":0.975,"ok":true,"warp":{...}},
             "whisper":"...", "wer":0.0, "word_start_err_ms":[...] /* only lines with word_starts */ } ],
 "words":   [ /* all words, time-sorted: {w,start,end,speaker,line,shot,emph?} -> one-word-at-a-time captions */ ],
 "talking": [ {"speaker":"deepseek","line":"d1","start":9.517,"end":10.8} ],   // mouth/flap + highlight intervals
 "overlay": { /* verbatim from story/script.json */ },
 "outro_captions": { /* verbatim from story/script.json */ },
 "grid": { "bpm":101.636, "period":0.590344, "first_beat":0.1876, "beats_per_bar":4, "outro_start":33.247,
           "beats":[{"t":0.1876,"i":0,"bar":0,"beat":1}, ...], "downbeats":[...], "outro_beats":[...], "eighths":[...] },
 "sfx":   [ {"t":32.57,"name":"mate_hit","gain":0,"note":"..."} ],   // full cue list (riser/reverse_swell: t = where it lands)
 "music": { /* audio/music_opts.json */ },
 "audio": { "narration":"build/narration.wav", "lines":"build/lines/<id>.wav", "music":"build/music.wav",
            "sfx":"build/sfx.wav", "mix":"build/mix.wav", "dialogue_lufs": -15.0 },
 "problems": [ "..." ]
}
```
Times are in seconds on the final timeline. A word's `end` is when its sound stops, not when the next word starts. For one-word captions, hold each word until the next word's `start`, or until its line's `end` plus a hold.

## Music
`audio/music.py` is original: C minor, a VI–iv–i–V loop (A♭ | Fm | Cm | G7), our own lead melody, 101.636 BPM on the reference grid. The gliding 808 doubles as the kick. There are claps on 2 and 4, 8th/16th hats with triplet rolls, a pad with kick pump, and in the outro a bell/pluck lead and an airy vox pad.
- The bed runs under the dialogue (as in the reference), darker and lower, with 1-beat stops before bars 2, 4 and 8 (4.91, 9.63 = title card, 19.08 = queen reveal).
- A riser and break lead into the drop at 33.247, and the outro runs to the end. Dips (muffle plus duck) are at 34.85–35.62 and 41.85–42.66 for the fades to black.

Owner song: drop a file at `music_in/outro.wav|mp3|m4a|flac` (this folder should be git-ignored). It replaces our outro from 33.247. `file_offset` is the time in the file that lands on the drop, and `file_gain_db` trims its level after loudness matching. Set `"mode": "synth"` in `audio/music_opts.json` to ignore the file.

## Mix
Mix bus:
- Voice is the reference level.
- The music bed is set to `--bed-below-voice` LU under the voice (0.5 by default), then sidechain-ducked by up to `--duck` dB (3 by default) while the voice is active. This gives an effective bed about 3.5 LU under the voice; the reference has its bed about 0.5 LU under, but mostly sub-bass.
- SFX bus at −9 dB.
- 25 Hz high-pass, then loudness to −14 LUFS with a look-ahead limiter to −1 dBTP.

`build/mix_report.json` has the measured numbers next to the reference's.
