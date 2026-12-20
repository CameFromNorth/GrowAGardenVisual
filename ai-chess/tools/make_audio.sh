#!/usr/bin/env bash
# Whole audio side, in order. Usage: tools/make_audio.sh [--no-whisper]
set -euo pipefail
cd "$(dirname "$0")/.."
python3 tools/build_audio.py "$@"   # TTS + fitting -> build/narration.wav, build/lines/*.wav, build/timeline.json
python3 tools/sfx.py                # cue sheet -> build/sfx.wav
python3 tools/music.py              # bed + outro (or music_in/outro.*) -> build/music.wav
python3 tools/mix.py "$@"           # -> build/mix.wav (-14 LUFS, -1 dBTP), build/mix.m4a, build/mix_report.json
