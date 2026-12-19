#!/usr/bin/env python3
"""Tile images into one sheet: tile2.py out.png cols width img1 img2 ... (labels = file stems)"""
import sys
from PIL import Image, ImageDraw
out, cols, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ims = [Image.open(p).convert("RGB") for p in sys.argv[4:]]
h = int(w * ims[0].height / ims[0].width)
rows = (len(ims) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * h), (40, 0, 40))
d = ImageDraw.Draw(sheet)
for i, (im, p) in enumerate(zip(ims, sys.argv[4:])):
    x, y = (i % cols) * w, (i // cols) * h
    sheet.paste(im.resize((w, int(w * im.height / im.width)), Image.LANCZOS), (x, y))
    d.text((x + 4, y + 4), p.split("/")[-1][-14:-4], fill=(255, 255, 0))
sheet.save(out)
