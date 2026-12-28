"""is another render at work on this machine?   python polite.py   -> waits until the others have been quiet for 25 s"""
import os
import re
import time

OTHER = re.compile(r"(fools-carousel|two-queens|glass-heart|block-money|photo_set/render)")
TICK = os.sysconf("SC_CLK_TCK")


def usage():
    out = {}
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                c = open(f"/proc/{p}/cmdline").read().replace("\0", " ")
                if "one-nil" in c or "/shell-snapshots/" in c or "claude" in c.split(" ")[0]:
                    continue
                cwd = os.readlink(f"/proc/{p}/cwd")
                if OTHER.search(c) or OTHER.search(cwd):
                    q = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
                    out[p] = (int(q[11]) + int(q[12])) / TICK
            except OSError:
                pass
    return out


def busy(dt=1.0, limit=.5):
    """cores used by the other films"""
    a = usage()
    time.sleep(dt)
    b = usage()
    return sum(v - a.get(p, 0) for p, v in b.items() if p in a or v < dt * 4) / dt > limit


if __name__ == "__main__":
    quiet = time.time()
    while time.time() - quiet < 25:
        if busy():
            quiet = time.time() + 5
        time.sleep(2)
