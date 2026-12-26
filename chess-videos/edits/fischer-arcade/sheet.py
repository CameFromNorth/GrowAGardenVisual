"""sheet.py video t0 step n cols name : frames of a video as a contact sheet."""
import subprocess, sys, numpy as np
from PIL import Image
v, t0, st, n, cols, name = sys.argv[1], *map(float, sys.argv[2:4]), *map(int, sys.argv[4:6]), sys.argv[6]
w, h = int(sys.argv[7]) if len(sys.argv) > 7 else 270, 0; h = w * 16 // 9
r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-i", v, "-vf", f"fps={1/st}:round=near,scale={w}:{h}:flags=area" if st > 1/29 else f"scale={w}:{h}:flags=area", "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
a = np.frombuffer(r, np.uint8).reshape(-1, h, w, 3); rows = -(-len(a) // cols); o = np.zeros((rows * h, cols * w, 3), np.uint8)
for i, f in enumerate(a): o[i // cols * h:i // cols * h + h, i % cols * w:i % cols * w + w] = f
Image.fromarray(o).save(name, quality=90); print(name, o.shape)
