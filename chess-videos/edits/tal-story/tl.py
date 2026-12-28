"""The timeline of the film, read from timeline.json and turned into what the renderer needs: runs (one picture or one stretch of a game),
the game position at every ply, words on screen, and the way the camera goes over the board."""
import json
import math
import re
from pathlib import Path

import chess
import chess.pgn

import layout as L

FPS = L.FPS
HARD = ("key", "sac", "mate")
MARK_IN = .30                                           # seconds an arrow needs to be drawn


def words(s):
    return re.sub(r"[^\w']+", " ", (s or "").lower()).split()


def load_game(name):
    for d in (L.GAMES, L.BUILD / "games", Path(__file__).resolve().parent / "mock_games"):
        if (d / f"{name}.pgn").exists():
            g = chess.pgn.read_game(open(d / f"{name}.pgn"))
            return list(g.mainline_moves()), g.board()
    raise SystemExit(f"no game {name}.pgn in edits/games")


def step(b, m):
    """plays m on b and returns everything the board needs to show it"""
    assert m in b.legal_moves, (b.fen(), m)
    p, cap, rook = b.piece_at(m.from_square), None, None
    if b.is_en_passant(m):
        cap = chess.square(chess.square_file(m.to_square), chess.square_rank(m.from_square))
    elif b.is_capture(m):
        cap = m.to_square
    if b.is_castling(m):
        r = chess.square_rank(m.from_square)
        rook = (chess.square(7, r), chess.square(5, r)) if chess.square_file(m.to_square) == 6 else (chess.square(0, r), chess.square(3, r))
    before = {s: q.symbol() for s, q in b.piece_map().items()}
    san = b.san(m)
    b.push(m)
    return dict(san=san, a=m.from_square, b=m.to_square, piece=p.symbol(), cap=cap, rook=rook, before=before, after={s: q.symbol() for s, q in b.piece_map().items()},
                check=b.is_check(), mate=b.is_checkmate(), king=b.king(b.turn))


def number(ply):
    return f"{(ply + 1) // 2}{'.' if ply % 2 else '...'}"


class Run:
    """one picture without a cut: kind board | shot | card | black"""

    def __init__(self, kind, t0):
        self.kind, self.t0, self.t1, self.beats = kind, t0, t0, []


class Timeline:
    def __init__(self, path):
        d = json.load(open(path))
        self.d, self.beats, self.duration = d, d["beats"], float(d["duration"])
        assert d.get("fps", 30) == FPS and list(d.get("size", [L.W0, L.H0])) == [L.W0, L.H0], f"30 fps, {L.W0}x{L.H0} only"
        self.nf = round(self.duration * FPS)
        self.chapters = d.get("chapters") or []
        self.mix = (d.get("audio") or {}).get("mix")
        self.games = {}
        self.runs = []
        t = 0.0
        for b in self.beats:
            assert abs(b["t0"] - t) < .02 and b["t1"] > b["t0"], (b["id"], "beats must follow each other without gaps", t, b["t0"])
            t = b["t1"]
        assert abs(t - self.duration) < .05, ("the beats end at", t, "the film at", self.duration)
        self._runs()
        for r in self.runs:
            if r.kind == "board":
                self._camera(r)

    # ---- runs -----------------------------------------------------------------------------------------------------------------
    def _runs(self):
        last = {}                                       # game -> ply on the board at the end of its last run
        for n, b in enumerate(self.beats):
            pic = b["picture"]
            r = self.runs[-1] if self.runs else None
            if pic == "shot":
                assert b["shot"] in L.SHOT_NAMES, (b["id"], "unknown shot", b["shot"])
                if not (r and r.kind == "shot" and r.shot == b["shot"]):
                    r = Run("shot", b["t0"])
                    r.shot = b["shot"]
                    r.turn = sum(q.kind == "shot" and q.shot == r.shot for q in self.runs)          # the second time the camera goes back
                    self.runs.append(r)
            elif pic == "board":
                q = b["board"]
                key = (q["game"], bool(q.get("flip")), bool(q.get("not_played")))
                if not (r and r.kind == "board" and r.key == key and r.ply == q["start_ply"]):
                    old = r
                    r = Run("board", b["t0"])
                    r.key, r.flip, r.not_played, r.moves, r.marks = key, key[1], key[2], [], []
                    if key[0] not in self.games:
                        self.games[key[0]] = load_game(key[0])
                    mv, bd = self.games[key[0]]
                    bd = bd.copy()
                    chain = old and old.kind == "board" and old.not_played and r.not_played and old.key[0] == key[0] and old.ply == q["start_ply"]
                    if chain:
                        bd = old.bd.copy()
                    else:
                        for m in mv[:q["start_ply"]]:
                            bd.push(m)
                    r.bd, r.ply = bd, q["start_ply"]
                    r.start = {s: p.symbol() for s, p in bd.piece_map().items()}
                    r.first = q["start_ply"]
                    was = last.get(key[0])
                    # a visible jump: the game goes on later than where we left it, or we enter it in the middle, or return after a line that was not played
                    r.jump = not r.not_played and q["start_ply"] > 0 and was != q["start_ply"]

                    r.prev = (mv[q["start_ply"] - 1].from_square, mv[q["start_ply"] - 1].to_square) if q["start_ply"] and not r.not_played else None
                    r.prev_san = None
                    if r.prev and not r.jump:           # the game goes on after another picture: the last move is still written there
                        x = self.games[key[0]][1].copy()
                        for m in mv[:q["start_ply"] - 1]:
                            x.push(m)
                        r.prev_san = x.san(mv[q["start_ply"] - 1])
                    self.runs.append(r)
                mv = self.games[key[0]][0]
                for m in q.get("moves") or []:
                    assert m["ply"] == r.ply + 1, (b["id"], "plies must follow each other", r.ply, m["ply"])
                    if m.get("uci"):
                        x = chess.Move.from_uci(m["uci"])
                    elif m.get("san"):
                        x = r.bd.parse_san(m["san"])
                    else:
                        assert not r.not_played or m["ply"] <= len(mv), (b["id"], "a move that was not played needs its san")
                        x = mv[m["ply"] - 1]
                    q1 = step(r.bd, x)
                    q1.update(ply=m["ply"], t=float(m["t"]), emph=m.get("emph") or "none")
                    r.moves.append(q1)
                    r.ply = m["ply"]
                r.marks += [dict(k) for k in q.get("marks") or []]
                if not r.not_played:
                    last[key[0]] = r.ply
            else:
                r = Run(pic, b["t0"])
                self.runs.append(r)
            r.beats.append(b)
            r.t1 = b["t1"]
        end = self.runs[-1]
        end.end = True                                  # the last picture carries the name
        rooms = {}
        for r in self.runs:
            r.end = r is end
            r.spans = []                                # words on screen: (line, accent, first second, last second)
            for b in r.beats:
                if b.get("line"):
                    if r.spans and r.spans[-1][0] == b["line"] and abs(r.spans[-1][3] - b["t0"]) < .02:
                        r.spans[-1][3] = b["t1"]
                    else:
                        r.spans.append([b["line"], tuple(w for a in b.get("accent") or [] for w in words(a)), b["t0"], b["t1"]])
            r.spans = self._grow(r.spans)
            c = r.beats[0].get("chapter")
            r.chapter = next((i for i, q in enumerate(self.chapters) if q["id"] == c), None)
            room = r.beats[0].get("room") or (self.chapters[r.chapter].get("room") if r.chapter is not None else None)
            k = r.chapter if r.chapter is not None else 0
            g = r.key[0] if r.kind == "board" else None
            seen = rooms.setdefault(k, [])
            if g and g not in seen:
                seen.append(g)
            r.dark = k % 3 != 1                         # most rooms are dark, "brooklyn" and "the run" are white; inside a chapter every new game changes the room
            if g and k + 1 < max(2, len(self.chapters)) and seen.index(g) % 2:
                r.dark = not r.dark
            if room:
                r.dark = room == "dark"
            if r.kind == "board" and r.not_played:
                r.dark = True
        for a, b in zip(self.runs, self.runs[1:]):      # how one picture goes over into the next
            kinds = {a.kind, b.kind}
            a.out = b.into = "dive" if "shot" in kinds and kinds <= {"shot", "board"} else "cut"
        self.runs[0].into, end.out = "open", "end"

    @staticmethod
    def _grow(spans):
        """"check." / "check. check." / ..: a line that only gets longer stays where it is, and the new words are struck into it.
        span: [line, accent, first second, last second, None or the second every word appears]"""
        out = []
        for q in spans:
            p = out[-1] if out else None
            if p and abs(p[3] - q[2]) < .02 and len(q[0]) > len(p[0]) and q[0].split()[:len(p[0].split())] == p[0].split():
                k = p[4] or [p[2]] * len(p[0].split())
                out[-1] = [q[0], q[1], p[2], q[3], k + [q[2]] * (len(q[0].split()) - len(k))]
            else:
                out.append([*q, None])
        return out

    def run_at(self, t):
        for r in self.runs:
            if t < r.t1:
                return r
        return self.runs[-1]

    def dive(self, r):
        """seconds the camera falls out of run r: never over a move that is still landing"""
        if r.out != "dive":
            return 0.0
        free = r.t1 - max([m["t"] + .22 for m in r.moves] + [r.t0 + .5]) if r.kind == "board" else .45
        return min(.42, max(.10, free))

    def rise(self, r):
        if r.into != "dive":
            return 0.0
        free = min([m["t"] - .30 for m in r.moves] + [9e9]) - r.t0 if r.kind == "board" else .6
        return min(.55, max(.16, free))

    # ---- the camera over the board ---------------------------------------------------------------------------------------------------
    @staticmethod
    def cell(r, s):
        """column and row of a square on the screen"""
        f, k = chess.square_file(s), chess.square_rank(s)
        return (7 - f, k) if r.flip else (f, 7 - k)

    def _frame(self, r, squares, z, full):
        """centre (in squares) and zoom that show all these squares inside the window"""
        c = [self.cell(r, s) for s in squares]
        x0, x1, y0, y1 = min(q[0] for q in c), max(q[0] for q in c) + 1, min(q[1] for q in c), max(q[1] for q in c) + 1
        w, h = (L.W0 if full else L.WIN[0]) / L.SQ, L.WIN[1] / L.SQ
        z = min(z, w / (x1 - x0 + 1.3), h / (y1 - y0 + 1.5))
        if full:
            z = max(z, 1.98)                            # the board fills the whole picture
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - .12
        ex, ey = .42, .42                               # how much of the wall may show beside the board
        hw, hh = w / 2 / z, h / 2 / z
        lim = lambda c, h_, e: 4.0 if 2 * h_ >= 8 + 2 * e else min(8 + e - h_, max(h_ - e, c))
        cy = lim(cy, hh, ey)
        if L.VERTICAL and cy - hh > -ey:                # the wall above cuts between two rows, not through the pieces of one
            top = min([-ey] + [k - .07 for k in range(1, 8)], key=lambda q: abs(q - cy + hh))
            cy = top + hh
        return lim(cx, hw, ex if not full else .02), cy, z

    def _camera(self, r):
        """events: [start, arrival, leaving, back, centre x, centre y, zoom, kind, whole picture, chained to the event before]"""
        ev = []
        T1 = r.t1 - self.dive(r)
        line = lambda a, b: any(s[2] - .1 < b and s[3] > a for s in r.spans)
        for i, m in enumerate(r.moves):
            if m["emph"] not in HARD:
                continue
            t = m["t"]
            nxt = r.moves[i + 1]["t"] if i + 1 < len(r.moves) else 1e9
            squares = [m["b"]]
            if m["mate"] or m["emph"] == "mate" or (m["check"] and m["emph"] == "key"):
                squares.append(m["king"])
            if m["emph"] == "sac":                      # show what is really given away: the piece that the next move of the game takes
                q = self._given(r, m)
                worth = lambda s, pos: dict(p=1, n=3, b=3, r=5, q=9).get(pos.get(s, "x").lower(), 0)
                if q is not None and m["cap"] is not None and worth(q, m["after"]) <= worth(m["cap"], m["before"]):
                    q = None                            # it took more than it loses: the eye stays with the capture itself
                if q is not None and q != m["b"]:
                    squares.append(q)
                m["given"] = m["b"] if q is None else q
            hold = min(1.35, nxt - t - .95)
            for k in r.marks:                           # an arrow comes while we are there: let it be seen from here
                q = [chess.parse_square(k[n]) for n in ("from", "to") if k.get(n)]
                if t - .2 <= k["t0"] <= t + max(hold, 0) + .7 and hold > .15 and nxt - k["t0"] > 1.6:
                    squares += [s for s in q if s not in squares]
                    hold = max(hold, min(k["t0"] + 1.6 - t, nxt - t - .95, k["t1"] - t))
            if m["emph"] == "mate":
                hold = min(2.6, T1 - t)
            if hold < .15:                              # the next move comes at once: stay with both of them, a little wider
                squares += [r.moves[i + 1]["b"], r.moves[i + 1]["a"]]
                hold = max(.15, nxt - t + .15)
            t0 = max(r.t0, t - .46, ev[-1][3] if ev else r.t0)
            if ev and ev[-1][3] > t - .25:              # still on the way back from the last landing: go on from there
                ev[-1][3] = ev[-1][2] = t0 = max(ev[-1][1] + .05, t - .46)
            t2 = min(t + hold, T1)
            t3 = min(t2 + .62, r.t1) if t2 < T1 else r.t1 + 9
            full = not line(t0, t3) and not r.not_played and len(squares) <= 2 and m["emph"] != "mate"
            z = dict(key=1.62, sac=1.72, mate=1.60)[m["emph"]] * (1.28 if full else 1)
            ev.append([t0, t, t2, t3, *self._frame(r, squares, z, full), "hit", full])
        # where nothing happens for a while the camera goes and looks at something
        busy = sorted([(r.t0, r.t0 + .3)] + [(m["t"] - .45, m["t"] + .35) for m in r.moves] + [(e[0], e[3]) for e in ev] + [(k["t0"] - .1, k["t0"] + .5) for k in r.marks if k["t0"] < r.t1] + [(T1, 9e9)])
        merged = []
        for a, b in busy:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        n = 0
        for (_, a), (b, _) in zip(merged, merged[1:]):
            if b - a < 2.6:
                continue
            a += .25
            cnt = max(1, round((b - a) / 4.2))
            d = (b - a) / cnt
            for j in range(cnt):
                s0 = a + j * d
                look = self._interest(r, s0 + .8, n)
                n += 1
                stay = b > 1e8 or (j == cnt - 1 and b >= T1 - .01)
                e = [s0, s0 + min(1.7, d * .42), s0 + d - 1.25 if not stay else r.t1 + 9, s0 + d - .05 if not stay else r.t1 + 9, *self._frame(r, look, 1.30, False), "slow", False]
                if e[2] > e[1]:
                    ev.append(e)
        ev.sort()
        for p, q in zip(ev, ev[1:]):
            if p[3] > q[0] - .02:                       # still there when the next one starts: go on from there, not from the whole board
                p[2] = p[3] = q[0]
                q.append(True)
        r.ev = [(*e[:9], len(e) > 9) for e in ev]

    def _given(self, r, m):
        mv = self.games[r.key[0]][0]
        k = next((q for q in r.moves if q["ply"] == m["ply"] + 1), None)
        if k:
            return k["cap"]
        if r.not_played or m["ply"] >= len(mv):
            return None
        return mv[m["ply"]].to_square if mv[m["ply"]].to_square in m["after"] else None

    @staticmethod
    def _interest(r, t, n):
        """the squares worth looking at: what an arrow points to, the last move, the king of the one who is in trouble"""
        k = [m for m in r.marks if m["t0"] - 1.2 <= t < m["t1"]]
        if k:
            return [chess.parse_square(q) for m in k for q in (m["from"], m.get("to")) if q]
        done = [m for m in r.moves if m["t"] <= t]
        pos = done[-1]["after"] if done else r.start
        his = "k" if r.flip else "K"
        king = next(s for s, p in pos.items() if p == (his if n % 2 else his.swapcase()))
        if done and n % 2 == 0:
            return [done[-1]["b"]]
        return [king]
