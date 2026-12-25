"""test.py name [w] [spp]: single test pictures"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2, numpy as np, chess
import look as L
import world as W

def pos_after(n):
    import chess.pgn
    g = chess.pgn.read_game(open(W.ROOT / "edits/games/zukertort-anderssen-1865.pgn")); b = g.board()
    for i, m in enumerate(g.mainline_moves()):
        if i < n: b.push(m)
    return {chess.square_name(s): p.symbol() for s, p in b.piece_map().items()}

def show(path, png, mix, ex=1.0):
    r = L.load(path); al, no = r["Denoising Albedo"], r["Denoising Normal"]
    x = 0
    for g, k in mix.items():
        im = r.get("Combined_" + g)
        if im is None or not k: continue
        x = x + L.denoise(im, al, no) * k
    cv2.imwrite(str(png), (L.srgb(L.aces(L.bloom(x * ex)))[..., ::-1] * 255 + .5).astype(np.uint8))
