"""Pose a figure by saying where its limbs point.  World axes: x right (his right hand side when he faces +y), y forward, z up."""
import math

import numpy as np

from body import J, PARENT
from skin import rot


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def two(a, b):
    """right-handed frame: first axis along a, second in the plane of a and b"""
    a = unit(a)
    b = unit(np.asarray(b, float) - np.dot(a, b) * a)
    return np.stack([a, b, np.cross(a, b)], 1)


def turn(yaw=0, pitch=0, roll=0):
    """hips and spine: yaw to his left, pitch forward, roll to his right; degrees"""
    return rot((0, 0, 1), yaw) @ rot((1, 0, 0), -pitch) @ rot((0, 1, 0), roll)


def pose(rest, hips=(0, 0, 0), spine=(0, 0, 0), chest=(0, 0, 0), look=None, head=(0, 0, 0), larm=None, rarm=None, lleg=None, rleg=None, lfoot=None, rfoot=None, lhand=None, rhand=None,
         shrug=(0, 0), frame="world"):
    """hips, spine, chest: (yaw, pitch, roll) in degrees, the last two relative to the part below.
    larm = (direction of the upper arm, direction of the forearm[, hinge]);  lleg = (thigh, shin[, hinge]);  foot = direction of the toes
    look = direction of the face.  frame: "world", or "hips": the directions are given as if the hips stood straight.  -> R[31, 3, 3]"""
    H = hips if isinstance(hips, np.ndarray) else turn(*hips)
    G = {-1: np.eye(3)}
    T = H if frame == "hips" else np.eye(3)
    w = lambda v: T @ unit(v)
    G[J["Hips"]] = H
    for n in ("LHipJoint", "RHipJoint"):
        G[J[n]] = H
    S1 = H @ turn(*(np.array(spine) * .45))
    S2 = S1 @ turn(*(np.array(spine) * .55))
    S3 = S2 @ turn(*chest)
    G[J["LowerBack"]], G[J["Spine"]], G[J["Spine1"]] = S1, S2, S3
    # head
    if look is None:
        Hd = S3 @ turn(*head)
    else:
        f = w(look)
        up = unit(.75 * S3[:, 2] + .55 * np.array([0, 0, 1.0]))
        r = unit(np.cross(f, up))
        Hd = np.stack([r, f, np.cross(r, f)], 1) @ turn(*head)
    q0, q1 = S3, Hd
    d = q0.T @ q1
    ang = math.degrees(math.acos(np.clip((np.trace(d) - 1) / 2, -1, 1)))
    ax = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]])
    part = lambda k: q0 @ rot(ax, ang * k) if ang > 1e-3 else q0
    G[J["Neck"]], G[J["Neck1"]], G[J["Head"]] = part(.35), part(.68), Hd
    r = lambda n: rest[J[n]]
    for s, S, arm, hand, sh in ((-1, "Left", larm, lhand, shrug[0]), (1, "Right", rarm, rhand, shrug[1])):
        u0, f0 = r(S + "ForeArm") - r(S + "Arm"), r(S + "Hand") - r(S + "ForeArm")
        hinge0 = unit(np.cross(u0, f0))
        C = S3 @ rot((0, 1, 0), -s * sh)
        if arm is None:
            A = Fo = C
        else:
            u, f = w(arm[0]), w(arm[1])
            h = w(arm[2]) if len(arm) > 2 else np.cross(u, f)
            if np.linalg.norm(h) < .12:
                h = C @ hinge0
            C = C @ rot((0, 1, 0), -s * 22 * max(0.0, float(np.dot(u, S3[:, 2])))) @ rot((0, 0, 1), s * 14 * float(np.dot(u, S3[:, 1])))      # the shoulder follows the arm
            A = two(u, h) @ two(u0, hinge0).T
            Fo = two(f, h) @ two(f0, hinge0).T
        G[J[S + "Shoulder"]], G[J[S + "Arm"]], G[J[S + "ForeArm"]] = C, A, Fo
        Ha = Fo
        if hand is not None:                            # direction of the fingers[, direction of the back of the hand]
            h0 = r(S + "FingerBase") - r(S + "Hand")
            d1 = w(hand[0])
            b0 = unit(np.cross(h0, r(("L" if s < 0 else "R") + "Thumb") - r(S + "Hand"))) * -s
            b1 = w(hand[1]) if len(hand) > 1 else Fo @ b0
            Ha = two(d1, b1) @ two(h0, b0).T
        for n in ("Hand", "FingerBase", "HandFinger1"):
            G[J[S + n]] = Ha
        G[J[("L" if s < 0 else "R") + "Thumb"]] = Ha
    for s, S, leg, foot in ((-1, "Left", lleg, lfoot), (1, "Right", rleg, rfoot)):
        t0, c0 = r(S + "Leg") - r(S + "UpLeg"), r(S + "Foot") - r(S + "Leg")
        x0 = np.array([1.0, 0, 0])
        if leg is None:
            A = K = H
        else:
            t, c = w(leg[0]), w(leg[1])
            h = w(leg[2]) if len(leg) > 2 else np.cross(c, t)                               # the knee only bends backwards
            if np.linalg.norm(h) < .10:
                h = H @ x0
            A, K = two(t, h) @ two(t0, x0).T, two(c, h) @ two(c0, x0).T
        Fo = K
        if foot is not None:
            f0 = (r(S + "ToeBase") - r(S + "Foot")) * [1, 1, 0]
            d1 = w(foot)
            Fo = two(d1, K @ x0) @ two(f0, x0).T
        G[J[S + "UpLeg"]], G[J[S + "Leg"]], G[J[S + "Foot"]], G[J[S + "ToeBase"]] = A, K, Fo, Fo
    R = np.empty((31, 3, 3))
    for j in range(31):
        R[j] = G[PARENT[j]].T @ G[j]
    return R
