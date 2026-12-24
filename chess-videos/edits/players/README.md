# players

Chess pieces as football players, in ink: bodies, kit, falling cloth, a renderer that draws like a finished anime frame, and two pistols made of chess pieces.
Used by `edits/two-guns`. Everything here is our own except the body data and the font (see below).

    import sys; sys.path.insert(0, ".../edits/players")
    from players import Player
    from props import Gun, Case
    from poses import pose, beaten
    import raster, toon

    p = Player("rook", "w", "g3")                          # piece, side, square on his back
    b = p.bake(R, root, fps=30, hands=("run", "run"))      # R[frame, 31, 3, 3], root[frame, 3]: motion and falling cloth
    P = raster.camera((1, 2, .4), (0, 0, 1.1), 1600)       # 3 x 4, world metres -> pixels of a 1080 x 1920 picture
    L = toon.render([(b, 0), (Gun("w"), M)], P, dict(key=(-.6, .6, .6), rim=(.7, -.6, .3)))
    picture = toon.compose(L, background)

**Convention.** Metres, z up, facing +y, left = -x, floor z = 0. Rest pose = A-pose of the CMU skeleton with every joint frame = world frame.
`G[j] = G[parent] @ R[j]`, `p[j] = p[parent] + G[parent] @ (rest[j] - rest[parent])`. Use `p.rest` and `p.height` of each player: bodies differ.

**Frames** may be a number (also between two frames) or an explicit `(R, root[, hands])`; the folds of the nearest frame are carried over.
**Hands** relaxed, open, blade, fist, run, half, spread, claw. **Eyes** `eyes=[(open, look x, look y), ...]`. **Leave out** `hide=["LeftLeg", ...]`.
**Layers** color, alpha, ink (premultiplied), rim, spec, shade, eyes (own glow), id, depth, normal, velocity. `compose(..., glow=2.5)` turns the eyes and the fire up.
**Pawns** get their body from the file of the square (`body.PAWNS`): a tall, c barrel, d stocky, f small, g bull, h lanky.
**Pistols** `(gun, M)` or `(gun, (M, cock, turn))`: barrel along +y, up +z, hip end at the origin, muzzle at y = 1. `(Case("w"), M)`: a pawn, 0.12 m, stands on z = 0.
**Beaten** `R, root, hands = beaten(p, yaw=20, at=(x, y))`: eight poses for a7 to h7.

| File | What |
|---|---|
| `body.py` | morphs the bodies, skeleton, weights, one smooth subdivision |
| `kit.py`, `assets.py` | shirt, shorts, socks, gloves, boots, neck, pen lines on the muscles -> `build/edits/players/<body>.npz` |
| `heads.py` | the six heads and where the eyes are |
| `skin.py`, `poses.py` | dual quaternion skinning, hands; poses from directions of the limbs |
| `cloth.py` | shirt over shorts over body, position based, with wind and ground |
| `players.py` | `Player`, `Baked` |
| `raster.py`, `toon.py` | z-buffer, clean tones, contour and muscle strokes, folds, rim, highlights |
| `props.py` | pistol and cartridge |
| `sheet.py` | the character sheet -> `build/edits/players/sheet` |
| `icons.py` | the eight men of the wall as flat signs for 80 x 88 pixels: alight, beaten, crossed out -> `build/edits/players/icons` |

**Rebuild the bodies** (4 to 8 s each, only when missing or changed). Once: `python3 -m venv --system-site-packages build/edits/players/venv` and there
`pip install gpytoolbox scikit-image fast-simplification numpy scipy`; the clone of `makehumancommunity/mpfb2` is found through `MPFB_DATA`. Then
`build/edits/players/venv/bin/python edits/players/assets.py [body ...]`; `<body>_gk` is a goalkeeper of any kind.

**Speed** (4 cores): bake 0.05 s per frame and player on one core, five players 1080 x 1920 about 1.3 s with velocity. `PLAYERS_THREADS=2` limits the cores.

**Sources.** Body mesh, morph targets, skeleton and weights: MakeHuman / MPFB assets, CC0 1.0, read from the clone, not copied here. Font on the shirts: Saira
Condensed Black Italic, SIL Open Font License 1.1 (`fonts/OFL-Saira.txt`).
