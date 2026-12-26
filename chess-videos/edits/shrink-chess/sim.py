"""Shrink chess, the rules in plain Python (no chess library): the referee of the film.  search.cpp plays, this file checks.

Normal chess.  After every 5 moves by each side (10 single moves) the outer ring of what is left of the board burns: 8x8 -> 6x6 -> 4x4 -> 2x2.
Everything on it is gone, and nothing can move on to or through burnt squares.  A king that stands on it loses; both kings: draw.
Mate and stalemate count before the ring burns.  Promotion exists only on ranks 1 and 8, so after the first ring no pawn can become a queen.
Castling is left out: it would put the king on the ring that burns first."""
EVERY = 10
FILES = "abcdefgh"
STEP = dict(N=[(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)], B=[(1, 1), (1, -1), (-1, 1), (-1, -1)], R=[(1, 0), (-1, 0), (0, 1), (0, -1)])
STEP["Q"] = STEP["K"] = STEP["B"] + STEP["R"]
name = lambda s: FILES[s[0]] + str(s[1] + 1)
sq = lambda n: (FILES.index(n[0]), int(n[1]) - 1)
ring = lambda s: min(s[0], 7 - s[0], s[1], 7 - s[1])


class Game:
    def __init__(self):
        self.b = {}
        for f, k in enumerate("RNBQKBNR"):
            self.b[f, 0], self.b[f, 1], self.b[f, 6], self.b[f, 7] = k, "P", "p", k.lower()
        self.white, self.level, self.ply, self.ep, self.over = True, 0, 0, None, None

    def alive(self, s):
        return self.level <= s[0] < 8 - self.level and self.level <= s[1] < 8 - self.level

    def king(self, white):
        return next(s for s, p in self.b.items() if p == ("K" if white else "k"))

    def reach(self, s, attack=False):
        """squares a piece goes to (own king ignored); attack: squares it hits"""
        p = self.b[s]
        w, k = p.isupper(), p.upper()
        foe = lambda t: t in self.b and self.b[t].isupper() != w
        if k == "P":
            d = 1 if w else -1
            hit = [t for t in ((s[0] - 1, s[1] + d), (s[0] + 1, s[1] + d)) if self.alive(t)]
            if attack:
                return hit
            out = [t for t in hit if foe(t) or t == self.ep]
            a, b = (s[0], s[1] + d), (s[0], s[1] + 2 * d)
            if self.alive(a) and a not in self.b:
                out.append(a)
                if s[1] == (1 if w else 6) and self.alive(b) and b not in self.b:
                    out.append(b)
            return out
        out = []
        for dx, dy in STEP[k]:
            t = (s[0] + dx, s[1] + dy)
            while self.alive(t):
                if attack or t not in self.b or foe(t):
                    out.append(t)
                if t in self.b or k in "NK":
                    break
                t = (t[0] + dx, t[1] + dy)
        return out

    def check(self, white):
        k = self.king(white)
        return any(k in self.reach(s, True) for s, p in self.b.items() if p.isupper() != white)

    def _try(self, a, b):
        old, ep = dict(self.b), self.ep
        p = self.b.pop(a)
        if p.upper() == "P" and b == self.ep:
            self.b.pop((b[0], a[1]))
        self.b[b] = p
        bad = self.check(self.white)
        new, self.b, self.ep = self.b, old, ep
        return None if bad else new

    def legal(self):
        return [(a, b) for a, p in sorted(self.b.items()) if p.isupper() == self.white for b in self.reach(a) if self._try(a, b) is not None]

    def play(self, uci):
        """one single move; returns what happened"""
        assert self.over is None
        a, b = sq(uci[:2]), sq(uci[2:4])
        assert (a, b) in self.legal(), uci
        before, p = dict(self.b), self.b[a]
        cap = b if b in self.b else (b[0], a[1]) if p.upper() == "P" and b == self.ep else None
        others = [s for s, b2 in self.legal() if b2 == b and s != a and self.b[s] == p]
        self.b = self._try(a, b)
        if p.upper() == "P" and b[1] in (0, 7):
            self.b[b] = "Q" if self.white else "q"
        self.ep = (a[0], (a[1] + b[1]) // 2) if p.upper() == "P" and abs(a[1] - b[1]) == 2 else None
        self.ply += 1
        self.white = not self.white
        chk, stuck = self.check(self.white), not self.legal()
        san = ("" if p.upper() == "P" else p.upper()) + (name(a)[0] if cap and p.upper() == "P" else "")
        if others and p.upper() != "P":
            san += name(a)[0] if all(s[0] != a[0] for s in others) else name(a)[1]
        san += ("x" if cap else "") + name(b) + ("#" if chk and stuck else "+" if chk else "")
        r = dict(ply=self.ply, uci=uci, san=san, a=a, b=b, piece=p, cap=cap, taken=before.get(cap), before=before, after=dict(self.b), check=chk, king=self.king(self.white), burnt=None)
        if stuck:
            self.over = ("white" if not self.white else "black") if chk else "draw"
        elif self.ply % EVERY == 0:
            self.level += 1
            r["burnt"] = {s: q for s, q in self.b.items() if not self.alive(s)}
            self.b = {s: q for s, q in self.b.items() if self.alive(s)}
            if self.ep and not self.alive(self.ep):
                self.ep = None
            w, k = (c not in self.b.values() for c in "Kk")
            if w or k:
                self.over = "draw" if w and k else "black" if w else "white"
        r["over"] = self.over
        return r


def replay(moves):
    g = Game()
    return [g.play(m) for m in moves.split()], g
