"""The insert as data: beats, the pose of the rook at any time, the camera. One square = 1 unit, a1 = (-3.5, -3.5), White at -y.

Everything follows from the few times below; change them and every step, the turn, the sit, the strands and the camera move with them."""
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "build/edits/road-to-mate-3d"
FEN = "1n2kb1r/p4ppp/4q3/4p1B1/4P3/8/PPP2PPP/2KR4 w k - 0 17"      # before 17.Rd8#
FPS, W, H = 30, 1080, 1920

# clip frames, given by the film (clip frame 0 = film frame 644 = 21.480 s, the drop of the song)
GO_F, STEP_F, SIT_F, NF = 26, (52, 78, 104, 129, 155, 181, 207), 232, 284
GRIP = 17 / FPS                                          # the hands close round the strands
GO = GO_F / FPS                                          # the first foot leaves d1
STEPS = [f / FPS for f in STEP_F]                        # d2 ... d8: the foot lands
SIT = SIT_F / FPS                                        # he sits
END = NF / FPS
LIFT = .13                                               # he stands on his feet: so high is the foot of the rook over the board

clamp = lambda u, a=0.0, b=1.0: np.minimum(b, np.maximum(a, u))
ease = lambda u: (lambda v: v * v * (3 - 2 * v))(clamp(u))
span = lambda t, a, b: ease((np.asarray(t, float) - a) / (b - a))


def sq(name):
    return ord(name[0]) - 97 - 3.5, int(name[1]) - 4.5


TURN = (STEPS[-1] + .10, STEPS[-1] + .50)                # he spins on d8


# ---- the pose, sampled finely and softened, so that nothing starts or stops with a jerk --------------------------------------
_HZ, _T0 = 240, -2.0
_t = np.arange(_T0, END + 2, 1 / _HZ)


def _soft(v, s):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(v, s * _HZ, axis=0, mode="nearest")


def _build():
    t, T = _t, [GO] + STEPS
    y, z, x, roll, yaw, pitch = (np.zeros_like(t) for _ in range(6))
    for k in range(7):
        a, b = T[k], T[k + 1]
        m = (t >= a) & (t < b)
        u = (t[m] - a) / (b - a)
        s = .42 * u + .58 * ease(u)
        if k == 0:
            s = ease(u) * (1 - u) + s * u
        if k == 6:
            s = s * (1 - u) + ease(u) * u
        y[m] = k + s
        sg = 1 if k % 2 == 0 else -1                     # the foot that swings: right, left, ...
        z[m] = .050 * np.sin(math.pi * u) ** 1.3 - .012 * np.exp(-((u - .97) / .07) ** 2)
        x[m] = -sg * .050 * np.sin(math.pi * u)         # the weight goes over the foot that stands
        roll[m] = sg * math.radians(3.4) * np.sin(math.pi * u)
        yaw[m] = sg * math.radians(6.0) * (u * 2 - 1)
        pitch[m] = np.radians(3.5 + 2.2 * np.sin(math.pi * u + .5))
    y[t >= T[-1]] = 7
    y = np.interp(t - .075 * span(t, T[1], T[2]) * (1 - span(t, T[-1], T[-1] + .2)), t, y)      # the foot arrives first, then the weight
    # rising at the grip, the turn on d8, the sit with its small give
    up = LIFT * span(t, GRIP - .15, GO + .05)
    turn = span(t, *TURN)
    d = (t - SIT)
    down = span(t, SIT - .34, SIT)
    give = np.where(d > 0, np.exp(-d / .16) * np.sin(d / .055) * .014, 0)
    lift = up * (1 - down) + give
    pitch += -math.radians(3.0) * span(t, SIT - .1, SIT + .5) + math.radians(5) * (span(t, SIT - .42, SIT - .15) - span(t, SIT - .1, SIT + .3))
    q = np.stack([x, y - 3.5, z * 1.0, lift, roll, yaw, pitch, math.pi * turn], 1)
    return _soft(q, .035)


_Q = _build()


def pose(t):
    """x y z of the foot of the rook, roll (over y), yaw, pitch (> 0: leans the way he looks), feet"""
    i = (t - _T0) * _HZ
    f = lambda a: np.array([np.interp(i, np.arange(len(a)), a[:, k]) for k in range(a.shape[1])])
    q = f(_Q)
    lift = max(0.0, q[2] + q[3])
    return dict(p=np.array([-.5 + q[0], q[1], lift]), roll=q[4], yaw=q[5] + (q[7] if SPIN else 0), pitch=q[6], lift=lift)


def feet(t):
    """left, right boot in the world: x, y, z of the heel's ground point, pitch (> 0: the toe is up), yaw. A planted boot does not move."""
    T, out = [GO] + STEPS, []
    ahead = .20                                          # it lands a little before the middle of the body
    for i, side in ((0, -1), (1, 1)):                    # right foot: steps 1, 3, 5, 7; left foot: 2, 4, 6 and the closing step
        plants = [(-1, -3.5 + (.06 if i == 0 else -.02))] + [(k, -3.5 + k + 1 + ahead - (.17 if k == 6 else 0)) for k in range(7) if (k % 2 == 0) == (i == 1)]
        x0 = -.5 + side * .175
        y, z, p = plants[0][1], 0.0, 0.0
        moves = [(T[k] - (.17 if k else .10), T[k + 1], a[1], b[1]) for a, b, k in zip(plants[:-1], plants[1:], [q[0] for q in plants[1:]])]
        if i == 0:
            moves.append((STEPS[-1] + .02, STEPS[-1] + .30, plants[-1][1], 3.5 - .02))
        for a, b, y0, y1 in moves:
            if t >= b:
                y = y1
                p = math.radians(17) * math.exp(-((t - b) / .040) ** 2)                     # heel first, then flat
            elif t > a:
                u = (t - a) / (b - a)
                y = y0 + (y1 - y0) * float(.25 * u + .75 * ease(u))
                z = .155 * math.sin(math.pi * u ** .80) ** 1.1 * (1 if b - a > .4 else .4)
                p = math.radians(-20) * max(0, 1 - u / .3) + math.radians(-40) * math.sin(math.pi * min(1, u / .55)) * (u < .55) + math.radians(17) * float(ease((u - .55) / .4))
            elif t > a - .16:
                p = math.radians(-20) * float(ease((t - a + .16) / .16)) * (1 - 0)
                y, z = y0, .0
        out.append([x0, y, z, p, 0.0])
    F = np.array(out)
    # on d8 they turn with him; seated, they are drawn in under the foot of the rook
    P = pose(t)
    g = float(span(t, TURN[0] - .06, TURN[0] + .10))
    if g > 0:
        s = float(span(t, SIT - .22, SIT))
        for i, side in enumerate((-1, 1)):
            c, n = math.cos(P["yaw"]), math.sin(P["yaw"])
            l = np.array([side * (.175 - .055 * s), -.04 - .04 * s])
            w = np.array([-.5 + c * l[0] - n * l[1], P["p"][1] + n * l[0] + c * l[1], .05 * math.sin(math.pi * float(span(t, *TURN)))])
            F[i, :3] = F[i, :3] * (1 - g) + w * g
            F[i, 3] *= 1 - g
            F[i, 4] = P["yaw"] - side * .0 * s
    return F


SPIN = True                                              # sim.py sets it to False: the cloth is simulated without the spin on d8 ...


def swirl(t, V):
    """... and the spin is put on afterwards: the lower the cloth, the later it follows, and it opens a little"""
    if t < TURN[0] - .1:
        return V
    p = pose(t)["p"]
    f = lambda q: np.interp((q - _T0) * _HZ, np.arange(len(_Q)), _Q[:, 7])
    low = clamp((p[2] + ZTOP - V[:, 2]) / ZTOP)
    a = f(t - .085 * low ** 1.3)
    w = (f(t + .01) - f(t - .03)) / .04 / 9.0                                  # speed, about 0 .. 1
    g = 1 + .14 * w * low ** 1.5
    x, y = (V[:, 0] - p[0]) * g, (V[:, 1] - p[1]) * g
    return np.stack([p[0] + np.cos(a) * x - np.sin(a) * y, p[1] + np.sin(a) * x + np.cos(a) * y, V[:, 2] + .035 * w * low ** 2], 1)


ZTOP = .93


def rot(P):
    cy, sy, cp, sp, cr, sr = math.cos(P["yaw"]), math.sin(P["yaw"]), math.cos(-P["pitch"]), math.sin(-P["pitch"]), math.cos(P["roll"]), math.sin(P["roll"])
    Z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    X = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Y = np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]])
    return Z @ X @ Y


def frame(t):
    """4x4 of the body"""
    P = pose(t)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = rot(P), P["p"]
    return M


SHOULDER = np.array([.20, .02, .80])


def arm(t, side):
    """hand and elbow in the frame of the body, side = -1 left, 1 right; the hands go out at the grip and stay behind a little under the load"""
    g, s = float(span(t, .10, GRIP)), float(span(t, STEPS[-1], SIT + .15))
    P = pose(t)
    f = feet(t)
    swing = -side * float(clamp(f[1, 1] - f[0, 1], -1, 1)) * .035 * (1 - s)
    rest, hold, seat = np.array([.47, .06, .48]), np.array([.60, -.03 + swing, .54]), np.array([.49, .25, .47])
    h = rest * (1 - g) + hold * g
    h = h * (1 - s) + seat * s
    k = float(span(t, TURN[0] - .05, TURN[0] + .10) - span(t, TURN[1] - .12, TURN[1] + .08))       # in the spin the arms are close to him
    h = h * (1 - k) + np.array([.34, .12, .58]) * k
    e = SHOULDER * .45 + h * .55 + np.array([.02, -.05, -.02])
    k = np.array([side, 1, 1])
    return h * k, e * k


def world(t, p):
    M = frame(t)
    return M[:3, :3] @ np.asarray(p, float) + M[:3, 3]


# ---- camera -----------------------------------------------------------------------------------------------------------------
def camera(t):
    """eye, target, angle of view (vertical, degrees), distance of the focus"""
    y = float(np.interp(t, _t, _soft(_Q[:, 1], .55)))
    u = float(span(t, 0, STEPS[-1]))                    # slow push in
    back, up = 6.2 - .9 * u, 1.55 - .05 * u
    s = float(span(t, STEPS[-1] - .5, END + .1))        # the rise at the end
    side = .45 - .45 * float(span(t, GO, STEPS[2])) - 1.68 * float(span(t, STEPS[4] + .12, STEPS[-1] + .18))      # past the king on c1 first, then to the left, so that Black's queen does not hide the king on e8
    eye = np.array([-.5 + side, y - back - .55 * s, up + 1.05 * s])
    aim = np.array([-.5 + .36 * float(span(t, STEPS[3], STEPS[-1])) - .02 * s, y + .35 * (1 - s), 1.13 + .21 * s])
    b = world(t, (0, 0, 1.0))
    f = float((b - eye) @ (aim - eye) / np.linalg.norm(aim - eye))
    return eye, aim, 40.0 - 2.0 * u, f
