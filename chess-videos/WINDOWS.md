# Running the films on Windows (the owner's PC)

Everything lives inside this folder; nothing is installed system-wide.

    uv venv --python 3.12 .venv
    uv pip install --python .venv/Scripts/python.exe chess pillow numpy numba scipy scikit-learn librosa soundfile pyloudnorm opencv-python-headless cairosvg
    uv venv --python 3.12 build/edits/photo_set/venv
    uv pip install --python build/edits/photo_set/venv/Scripts/python.exe mitsuba==3.10.0 pyoidn==2.5.1.0 numpy numba scipy scikit-image opencv-python-headless pillow

- `vendor/llvm/LLVM-C.dll`: taken from the LLVM 18.1.8 Windows release archive (only this file). Mitsuba's `llvm_ad_mono` needs it: set `DRJIT_LIBLLVM_PATH` to its full path before running any `photo.py` or `edits/photo_set/render.py`.
- `vendor/sf.exe`: Stockfish 17 (`stockfish-windows-x86-64-avx2.zip` from the official release). The code opens `vendor/sf`; Windows finds `sf.exe`.
- ffmpeg must be on PATH.
- The films' `build.sh` files call `.venv/bin/python` and `build/edits/photo_set/venv/bin/python`; on Windows these are `.venv/Scripts/python.exe` and `build/edits/photo_set/venv/Scripts/python.exe`.
- Songs go into `music_in/` (git-ignored), with the file names the films' `plan.py` files use.
