#!/usr/bin/env python3
"""Tiny original lo-fi backing track (90 BPM) so the demo has sound.

Usage: python3 music.py out.wav [seconds]
"""
import sys
import wave

import numpy as np

SR = 44100
BPM = 90
BEAT = 60 / BPM


def note(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def env(n, a, r):
    e = np.ones(n)
    ai = int(a * SR)
    ri = int(r * SR)
    if ai:
        e[:ai] = np.linspace(0, 1, ai)
    if ri:
        e[-ri:] *= np.linspace(1, 0, ri)
    return e


def main(out, dur):
    n = int(dur * SR)
    mix = np.zeros(n)
    t_all = np.arange(n) / SR

    # chords, one per bar: Am  F  C  G  (voiced warm and low)
    prog = [[57, 60, 64, 69], [53, 57, 60, 65], [48, 55, 60, 64], [55, 59, 62, 67]]
    bar = 4 * BEAT
    for b in range(int(dur / bar) + 1):
        ch = prog[b % 4]
        s = int(b * bar * SR)
        ln = min(int(bar * SR), n - s)
        if ln <= 0:
            break
        t = np.arange(ln) / SR
        pad = sum(np.sin(2 * np.pi * note(m) * t) + 0.3 * np.sin(2 * np.pi * note(m) * 2.003 * t)
                  for m in ch)
        mix[s:s + ln] += 0.05 * pad * env(ln, 0.25, 0.4)
        # sub bass on the root
        bass = np.sin(2 * np.pi * note(ch[0] - 12) * t)
        mix[s:s + ln] += 0.16 * bass * env(ln, 0.02, 0.3)

    # drums
    for i in range(int(dur / (BEAT / 2)) + 1):
        s = int(i * BEAT / 2 * SR)
        if s >= n:
            break
        beat_pos = i % 8
        if beat_pos in (0, 4, 5):  # kick
            ln = min(int(0.35 * SR), n - s)
            t = np.arange(ln) / SR
            f = 50 + 90 * np.exp(-t * 30)
            mix[s:s + ln] += 0.55 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)
        if beat_pos in (2, 6):  # soft clap
            ln = min(int(0.25 * SR), n - s)
            t = np.arange(ln) / SR
            noise = np.random.default_rng(i).normal(0, 1, ln)
            mix[s:s + ln] += 0.18 * noise * np.exp(-t * 18)
        ln = min(int(0.05 * SR), n - s)  # hat on every eighth
        t = np.arange(ln) / SR
        hat = np.random.default_rng(1000 + i).normal(0, 1, ln)
        hat = np.diff(hat, prepend=0)
        mix[s:s + ln] += (0.05 if beat_pos % 2 else 0.08) * hat * np.exp(-t * 80)

    # gentle fade in/out, soft clip
    mix *= np.clip(t_all / 0.3, 0, 1) * np.clip((dur - t_all) / 1.2, 0, 1)
    mix = np.tanh(mix * 1.4) * 0.8
    pcm = (mix * 32767).astype(np.int16)
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 18.0)
