"""the three key pictures: camera, position, light; used by stills.py (render) and comp.py (finish)"""
CAM = dict(
    tactical=dict(loc=(.30, -9.35, 12.3), target=(.30, 1.05, 0), hfov=41),
    vision=dict(loc=(.10, -7.3, 3.95), target=(-.86, .9, .62), hfov=48, fstop=2.6, focus=(-.3, .5, .3)),
    goal=dict(loc=(-.66, .95, .125), target=(.17, 4.0, 1.12), hfov=47, fstop=3.2, focus=(-.1, 3.5, .5), roll=-2.5),
)
PLY = dict(tactical=13, vision=30, goal=33)
HERO = dict(tactical="h1", vision="d1", goal="d8")
BALL = dict(tactical=(4.95, -4.9, .125), vision=(-.42, -2.72, .125), goal=(.46, 5.36, .98))
