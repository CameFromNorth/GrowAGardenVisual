#!/usr/bin/env bash
# Recreate the Python venv and the git-ignored vendor/ downloads from scratch.
#   ./setup.sh            # venv + TTS voices + stockfish
#   ./setup.sh --asr      # also the Whisper model used by tools/voice_eval.py (~1.3 GB unpacked)
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv
fi
.venv/bin/pip install -q --upgrade pip
# sherpa-onnx is pinned: 2.x dropped the built-in espeak-ng frontend that the Piper voices need.
.venv/bin/pip install -q "sherpa-onnx==1.13.8" chess pillow numpy cairosvg soundfile
# edits/pawn-race draws with skia-python, which needs libEGL/libGLESv2 (apt-get install -y libegl1 libgles2)

mkdir -p vendor/tts vendor/asr
REL=https://github.com/k2-fsa/sherpa-onnx/releases/download
for v in fettah fahrettin dfki; do
  d=vendor/tts/vits-piper-tr_TR-$v-medium
  if [ ! -d "$d" ]; then
    echo "downloading Turkish Piper voice: $v"
    curl -sSfL "$REL/tts-models/vits-piper-tr_TR-$v-medium.tar.bz2" | tar xj -C vendor/tts
  fi
done

if [ "${1:-}" = "--asr" ] && [ ! -d vendor/asr/sherpa-onnx-whisper-small ]; then
  echo "downloading Whisper small (sherpa-onnx)"
  curl -sSfL "$REL/asr-models/sherpa-onnx-whisper-small.tar.bz2" | tar xj -C vendor/asr
fi

# Stockfish 17 (optional: only used by script authors to check their lines)
if [ ! -e vendor/sf ]; then
  echo "downloading Stockfish 17"
  curl -sSfL https://github.com/official-stockfish/Stockfish/releases/download/sf_17/stockfish-ubuntu-x86-64-avx2.tar \
    | tar x -C vendor
  ln -sf "$(pwd)/vendor/stockfish/stockfish-ubuntu-x86-64-avx2" vendor/sf
fi

command -v ffmpeg >/dev/null || { echo "ffmpeg is required (apt-get install -y ffmpeg)"; exit 1; }
echo "setup done. Try: .venv/bin/python tools/render.py scripts/00-demo.json --draft"
