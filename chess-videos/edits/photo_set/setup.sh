#!/usr/bin/env bash
# One command: own Python environment (Mitsuba 3, denoiser) + meshes, all under build/edits/photo_set (git-ignored).
set -euo pipefail
cd "$(dirname "$0")"
B=../../build/edits/photo_set
mkdir -p "$B"
[ -x "$B/venv/bin/python" ] || python3 -m venv "$B/venv"
"$B/venv/bin/python" -c "import mitsuba, pyoidn, skimage, scipy, numba, cv2" 2>/dev/null ||
  "$B/venv/bin/pip" install -q mitsuba==3.10.0 pyoidn==2.5.1.0 numpy numba scipy scikit-image opencv-python-headless
NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-2} "$B/venv/bin/python" solids.py "${1:-300}"
