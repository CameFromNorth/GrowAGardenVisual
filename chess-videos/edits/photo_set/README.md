# photo_set: photo-real black-and-white chess pieces

Our own Staunton set, rendered as cut-outs with a clean alpha channel. No photos, no third-party models.

```bash
edits/photo_set/setup.sh            # once: helper environment + meshes in build/edits/photo_set (git-ignored), about 30 s
.venv/bin/python edits/photo_set/sample.py          # contact sheet -> build/edits/photo_set/sample.png
```

```python
import sys; sys.path.insert(0, "edits")             # from chess-videos/, with the project's normal .venv
from photo_set import cutout, sticker

im = cutout("knight", "black", yaw=25, pitch=5, roll=0, lens=50, light="rim", size=1200)     # uint8 RGBA, straight alpha
im = sticker(im, 14)                                # thick white outline
im, m = cutout("king", "white", size=900, meta=True)      # m["base"], m["top"]: pixel of foot and tip; m["unit"]: px per square
head = cutout("king", "white", aim=1.5, view=1.1, light="top", size=1920, aspect=.5625)      # close-up, full frame
```

* kinds: pawn knight bishop rook queen king; colours: white black. Add `compact=True` for short, wide board versions.
* `yaw` turns the piece (0: knight looks left, 180: right; king's cross faces us), `pitch` lifts the camera, `roll` tilts the picture.
* `lens`: 24 wide and dramatic, 85 normal, 200 flat. `light`: studio, rim, flat, top, under, side.
* `aim` / `view`: height of the picture's centre and height of the view, in board squares. Default shows the whole piece.
* Rendering is about 4 s for 900x720 at 64 samples; results are cached by their parameters in build/edits/photo_set/cache.
  Threads: environment variable `PHOTO_THREADS` (default 2). For a turning piece, step `yaw` and keep `aim` and `view` fixed.
* Files: `solids.py` shapes and meshes, `render.py` Mitsuba 3 worker with denoiser, `__init__.py` the call you use.
