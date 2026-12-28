#!/usr/bin/env python3
"""Build a Stil 4 "mix" edit for any real game that ends in checkmate (8-40 moves per side).

  .venv/bin/python scripts4/build_game.py --pgn "1.e4 e5 2.Nf3 d6 ... 17.Rd8#" --id opera-game \\
        --white "Paul Morphy" --black "Duke Karl / Count Isouard" --event "Paris 1858" \\
        [--white-short MORPHY --black-short "DUKE & COUNT"] [--music <wav | manifest name>] \\
        [--template music_in/song.mp3 ...] [--hook "text"] [--target 26] [--render --workers 4]
        [--no-main --song music_in/song.mp3 --song-name slug --song-hit 26.33 [--song-start 11] [--song-stop 19.12]
         [--song-hit2 5.04]] [--key-ply N] [--full-game]

What it does (all chess facts come from python-chess + engine4/classify.py, nothing is typed by hand):
  1. parses + verifies the moves (legal, the last one mates), classifies every move (Stockfish, cached) and writes
     build/style4/classify_<id>.txt
  2. picks the hook = the key move that goes on the music's drop: the first brilliant (else great) move of the
     winner in the final combination, else the start of the forced mate, else the mating move
  3. picks the "critical" ply on the build's downbeat: the loser's blunder/mistake/miss in the 6 plies before the
     key move, else simply the opponent's last move; earlier blunders/mistakes get their own pop in the run-up
  4. lays the run-up out backwards from the critical ply: book moves 1 beat, middlegame 1 beat, the last 4 plies
     before the critical one 2 beats; if the edit is too long the early middlegame becomes rapid half-beat moves
     (small badges, no pills), then fluid fast-forward morphs; if too short, middlegame moves slow down
  5. "Mix" structure (STYLE4.md): hook 0-1.5 s -> names/event -> run-up -> critical ply on a downbeat ->
     "<Side> to move. Mate in N. Find it." (riser, slow-mo push, speed-ramped key move) -> key move exactly on the
     drop -> rest of the mating sequence on following beats -> CHECKMATE on a downbeat -> short engine review card
     -> ends on a beat while the board morphs back to the hook position (loop)
  6. writes scripts4/<id>.json on an original track from assets4/music/manifest.json (a different one per video)
     and, per --template, scripts4/<id>-template[N].json fitted to that song (pre-drop and post-drop lengths are the
     song's; rendered only into the git-ignored out4/private/)
     and, per --song, scripts4/<id>-<slug>.json: a window of that song with the key move on the beat nearest to
     --song-hit (bar-aligned start, optional hard stop; STYLE4.md "Song edits")
  --full-game: the whole game up to the key move is played (every ply from move 1 on the beat grid, one per beat,
     never faster than ~0.35 s, slower before the blunder; no fast-forward morphs); song ids get a "-full" suffix
  --resigned-mate: for games that ended by resignation: every real move, a "<Loser> resigned." caption, then
     Stockfish's forced mate (<= 6) played as a marked ENGINE LINE (not counted on the review card)
  --style velocity: a short, fast creative preset for --song cuts (STYLE4.md "Velocity preset"); id suffix "-velocity"
  7. --render: tools/render4.py for each script (out4/<id>.mp4 + out4/<id>_silent.mp4; templates/songs -> the song
     version in out4/private, plus out4/<id>_silent.mp4 and out4/<id>_sfx.mp4 of the same cut without the song)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402

from engine2 import jsonfmt  # noqa: E402
from engine2.timeline import sq_xy  # noqa: E402
from engine4 import classify as C  # noqa: E402
from engine4 import theme as TH  # noqa: E402

MANIFEST = ROOT / "assets4" / "music" / "manifest.json"
PIECE = {chess.PAWN: "PAWN", chess.KNIGHT: "KNIGHT", chess.BISHOP: "BISHOP", chess.ROOK: "ROOK", chess.QUEEN: "QUEEN",
         chess.KING: "KING"}
POP_CLASSES = ("blunder", "mistake", "miss")
PILL_CLASSES = ("inaccuracy", "mistake", "blunder", "miss", "brilliant", "great")
WORD_S = 0.32          # >= 0.3 s per caption word (validate4) with a margin


# ------------------------------------------------------------------ game facts
def parse_moves(pgn: str, need_mate=True):
    s = re.sub(r"\{[^}]*\}|\([^)]*\)|\$\d+", " ", pgn)
    out = []
    for tok in s.split():
        if tok in ("1-0", "0-1", "1/2-1/2", "*"):
            continue
        tok = re.sub(r"^\d+\.+", "", tok)
        tok = tok.rstrip("!?")
        if tok:
            out.append(tok)
    b = chess.Board()
    for i, m in enumerate(out):
        try:
            b.push_san(m)
        except ValueError as e:
            raise SystemExit(f"move {i + 1} ({m}) is illegal: {e}")
    if need_mate and not b.is_checkmate():
        raise SystemExit("the game must end in checkmate (Stil 4 edits end on CHECKMATE; resigned games: --resigned-mate)")
    if not need_mate and b.is_game_over():
        raise SystemExit("--resigned-mate: the game already ends on the board (drop the option)")
    nw = (len(out) + 1) // 2
    if not 8 <= nw <= 40:
        print(f"warning: {nw} moves per side (builder is tuned for 8-40)")
    return out


ENGINE_MAX_MATE = 6     # --resigned-mate: the final real position must be a forced mate in <= 6
ENGINE_DEPTH = 30


def engine_mate_line(moves, depth=ENGINE_DEPTH, max_n=ENGINE_MAX_MATE):
    """--resigned-mate: the forced mate the resigning side saw, played by Stockfish 17 (Threads 1, Hash 64, fixed depth:
    deterministic). Step by step: at every position the engine's best move at `depth`; the winner's moves must shorten
    the mate by exactly one each time (a shortest mate), the defender plays the engine's longest defence. Returns
    (SAN list, N, winner_white); raises if the final real position is not a forced mate in <= max_n."""
    import chess.engine
    b = chess.Board()
    for m in moves:
        b.push_san(m)
    eng = chess.engine.SimpleEngine.popen_uci(str(C.SF))
    try:
        eng.configure({"Threads": 1, "Hash": 64})

        def mate_for(bb):
            sc = eng.analyse(bb, chess.engine.Limit(depth=depth))
            return sc["score"].pov(bb.turn).mate(), sc["pv"][0]
        m, _ = mate_for(b)
        if m is None or m == 0:
            raise SystemExit(f"--resigned-mate: the final position is not a forced mate at depth {depth} "
                             f"({eng.analyse(b, chess.engine.Limit(depth=depth))['score']})")
        winner_white = b.turn if m > 0 else not b.turn
        N = abs(m)
        if N > max_n:
            raise SystemExit(f"--resigned-mate: mate in {N} > {max_n}: too long for an honest short engine line")
        line, prev = [], N
        while not b.is_checkmate():
            mm, mv = mate_for(b)
            mover_wins = b.turn == winner_white
            dist = mm if mover_wins else -mm            # winner moves left
            if dist is None or dist <= 0 or dist > prev:
                raise SystemExit(f"--resigned-mate: engine line lost the mate at {b.fen()} (mate {mm})")
            prev = dist
            line.append(b.san(mv))
            b.push(mv)
            if len(line) > 2 * max_n + 1:
                raise SystemExit("--resigned-mate: engine line too long")
        return line, N, winner_white
    finally:
        eng.quit()


def boards(moves):
    b = chess.Board()
    out = [b.copy()]
    for m in moves:
        b.push_san(m)
        out.append(b.copy())
    return out                   # out[i] = position before ply i; out[-1] final


def opening_name(moves, rows):
    names = {}
    for f in sorted((ROOT / "assets4" / "openings").glob("*.tsv")):
        for line in f.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            b = chess.Board()
            ok = True
            for tok in parts[2].split():
                if re.match(r"^\d+\.", tok):
                    tok = re.sub(r"^\d+\.+", "", tok)
                    if not tok:
                        continue
                try:
                    b.push_san(tok)
                except ValueError:
                    ok = False
                    break
            if ok:
                names.setdefault(b.epd(), parts[1])
    b = chess.Board()
    name = None
    for m, r in zip(moves, rows):
        if r["class"] != "book":
            break
        b.push_san(m)
        name = names.get(b.epd(), name)
    return name


_SF_MATE = {}


def sure_mate(board, label, winner_white):
    """N for a "Mate in N" caption, only when it is certain: classifier (depth 20) and the validator's own check
    (Stockfish depth 22) agree and N <= 5 (longer mates: the engine's N is not always the shortest)."""
    n = mate_n(label, winner_white)
    if not n or n > 5:
        return None
    fen = board.fen()
    if fen not in _SF_MATE:
        import chess.engine
        eng = chess.engine.SimpleEngine.popen_uci(str(C.SF))
        try:
            _SF_MATE[fen] = eng.analyse(board, chess.engine.Limit(depth=22))["score"].pov(board.turn).mate()
        finally:
            eng.quit()
    return n if _SF_MATE[fen] == n else None


def impact_pop(bd, key, row, piece, mover_white):
    """Honest impact pop for a hero (drop) move that is NOT brilliant/great: styled like the hero pop, but the
    headline is a verified fact and the pill under it carries the move's real class.
      * a forced mate the move starts (classifier + Stockfish depth 22 agree, N <= 5): "MATE IN N"
        (the validator checks it on the position BEFORE the move: `claim_ply`);
      * else a real sacrifice (classifier flag: material really given up): "<PIECE> SACRIFICE";
      * else no pop (the badge pill alone)."""
    cls = row["class"]
    if cls in ("brilliant", "great") or cls not in TH.CLS:
        return None
    label = f"{TH.CLS[cls][2]} MOVE"
    sac = f"{PIECE[piece]} SACRIFICE" if (row.get("sacrifice") and piece != chess.PAWN) else None
    mn = sure_mate(bd[key], row["eval_before"], mover_white)
    if mn:
        return {"text": f"MATE IN {mn}", "kind": cls, "claim_ply": key,
                "sub": f"{TH.CLS[cls][2]} · {sac}" if sac else label}
    if sac:
        return {"text": sac, "kind": cls, "sub": label, "size": 104}
    return None


def mate_n(label, winner_white):
    m = re.fullmatch(r"(-?)M(\d+)", label or "")
    if not m:
        return None
    if (m.group(1) == "") != winner_white:
        return None
    return int(m.group(2))


# ------------------------------------------------------------------ story choices
def choose_story(moves, rows, key_override=None, ef=None):
    n = len(moves)
    ef = n if ef is None else ef              # --resigned-mate: plies >= ef are the engine line (never the key move)
    winner_white = rows[-1]["color"] == "white"
    wc = "white" if winner_white else "black"
    # forced-mate start: first winner ply from which every later eval_before is a mate for the winner
    m0 = n - 1
    for i in range(n - 1, -1, -1):
        if rows[i]["color"] == wc and mate_n(rows[i]["eval_before"], winner_white):
            m0 = i
        elif rows[i]["color"] == wc:
            break
    # the final combination: the forced mate (up to 16 plies after the key move) or the last 9 plies
    lo = max(min(m0, ef - 9), ef - 17) if ef < n else max(min(m0, n - 9), n - 17)
    window = [i for i in range(lo, ef) if rows[i]["color"] == wc]
    key = None
    for cls in ("brilliant", "great"):
        c = [i for i in window if rows[i]["class"] == cls]
        if c:
            key = c[0]
            break
    if key is None:
        key = m0 if n - 1 - m0 <= 16 else n - 1
        if key >= ef:                          # resigned: the hero is the winner's last real move
            key = max(i for i in range(ef) if rows[i]["color"] == wc)
    if key_override is not None:           # --key-ply: e.g. the second brilliant, mate right after (short songs)
        if not 0 < key_override < ef or rows[key_override]["color"] != wc:
            raise SystemExit(f"--key-ply {key_override}: must be a ply of the winner ({wc})")
        key = key_override
    # critical ply on the build downbeat
    cands = [i for i in range(max(1, key - 6), key) if rows[i]["color"] != wc and rows[i]["class"] in POP_CLASSES]
    rank = {"blunder": 0, "miss": 1, "mistake": 2}
    crit = min(cands, key=lambda i: (rank[rows[i]["class"]], -rows[i]["loss"], -i)) if cands else key - 1
    crit_pop = rows[crit]["class"] in POP_CLASSES
    # earlier pops in the run-up (the two worst loser errors before the critical ply, not book)
    early = [i for i in range(0, crit) if rows[i]["class"] in POP_CLASSES]
    early = sorted(sorted(early, key=lambda i: -rows[i]["loss"])[:2])
    return {"key": key, "crit": crit, "crit_pop": crit_pop, "early_pops": early, "winner_white": winner_white,
            "m0": m0}


# ------------------------------------------------------------------ layout
TIER = {"half": (0.4, 0.5), "beat": (0.5, 1.0), "slow": (0.9, 2.0)}    # (move duration, gap before landing) in beats


def runup_items(rows, story, tiers, morphs):
    """ordered items before the critical ply: ('ply', i, tier) / ('morph', a, b)"""
    crit = story["crit"]
    items = []
    i = 0
    while i < crit:
        mm = next((m for m in morphs if m[0] == i), None)
        if mm:
            items.append(("morph", mm[0], mm[1]))
            i = mm[1] + 1
            continue
        items.append(("ply", i, tiers[i]))
        i += 1
    return items


def layout_runup(items, story, rows):
    """backwards from the critical ply landing at beat 0 -> list of (item, landing beat, duration)."""
    pops = set(story["early_pops"])
    anc = story.get("anchor")                 # (ply, landing beat rel. to the critical ply): a song's second hit
    out = []
    nxt_land, nxt_gap, nxt_hold = 0.0, float(story.get("last_gap", 1 if story.get("tight") else 2)), 0.0
    for it in reversed(items):
        if it[0] == "morph":
            dur, gap = 2.0, 2.5
        else:
            dur, gap = TIER[it[2]]
        land = nxt_land - max(nxt_gap, nxt_hold)
        if it[0] == "ply" and it[1] in pops:
            land = min(land, nxt_land - story.get("pop_after", 0.0))  # --full-game: the headline gets 2 beats alone
            land = math.floor(land / 4 + 1e-9) * 4         # pops land on a downbeat (downbeats = crit mod 4)
            hold = 3.0
            if anc and it[1] == anc[0] and anc[1] <= land:
                land = anc[1]                              # ... or exactly on the song's second hit
                hold = 2.0
        else:
            land = math.floor(land * 2 + 1e-9) / 2
            hold = 0.0
            if anc and it[0] == "ply" and it[1] == anc[0] and anc[1] <= land:
                land = anc[1]                              # --full-game: any ply can sit on the song's second hit
        out.append((it, land, dur))
        nxt_land, nxt_gap, nxt_hold = land, gap, hold
    out.reverse()
    return out


def runup_span(lay):
    if not lay:
        return 0.0
    it, land, dur = lay[0]
    gap = 2.5 if it[0] == "morph" else TIER[it[2]][1]
    return -(land - gap)


def post_layout(n, key, beat=0.43):
    m = n - 1 - key
    if m == 0:
        return [], 0
    sp = 2 if m <= 6 and beat <= 0.6 else 1  # long forced mates / slow songs (a beat > 0.6 s): one ply per beat
    T = 4 * math.ceil(sp * m / 4)
    pos, prev = [], 0
    if sp == 1 and m > 1 and T - 2 >= m - 1:  # the key move keeps the screen for 2 beats (its pop), then 1 per ply
        for j in range(1, m + 1):
            p = max(prev + 1, 2 + round((T - 2) * (j - 1) / (m - 1)))
            pos.append(p)
            prev = p
    else:
        for j in range(1, m + 1):
            p = max(prev + 1, round(T * j / m))
            pos.append(p)
            prev = p
    pos[-1] = T
    return pos, T


def resigned_layout(n, key, ef, beat, cap_text):
    """--resigned-mate: landings (beats after the drop) of the plies after the key move. Real plies first (2 beats
    each), then the resignation caption (readable, >= 3 beats), then the engine line: a dashed arrow, then the move,
    2-3 beats apart; the mate on a downbeat (multiple of 4 after the drop). -> (pos, T, (cap_at, cap_len), first)"""
    m_real, m_eng = ef - 1 - key, n - ef
    pos, p = [], 0
    for _ in range(m_real):
        p += 2
        pos.append(p)
    cap_at = p + 1.0 if m_real else 2.75          # after the key move's pop (2.6 beats)
    cap_len = max(3.0, words_for(cap_text, beat) + 0.5)
    e0 = cap_at + cap_len + 1.5                   # arrow at cap end, the move lands 1.5 beats later
    sp = 2.0
    last = e0 + sp * (m_eng - 1)
    T = 4 * math.ceil(last / 4 - 1e-9)
    delta = T - last
    if m_eng > 1:                                 # spare beats: a little slower engine moves first (max 3 beats)
        add = min(delta / (m_eng - 1), 1.0)
        sp += add
        delta -= add * (m_eng - 1)
    cap_len += delta                              # the rest: the caption stays longer
    e0 += delta
    eng = [e0 + sp * j for j in range(m_eng)]
    eng[-1] = T
    return pos + eng, T, (cap_at, cap_len), m_real


FIND_MAX_S = 4.6        # the "<Side> to move / Mate in N" hold before the drop: at most ~one bar on slow songs


def find_beats(beat):
    """2 bars normally; on slow songs (< ~95 bpm: 2 bars > 4.6 s) one bar, so the hold stays ~3-4 s."""
    return 8 if 8 * beat <= FIND_MAX_S else 4


def fit(rows, story, beat, target_s, pre_beats_fixed=None, post_fixed=None, hook_beats=4, aux=None, full=False,
        names_beats=2):
    """choose tiers / morphs so the edit lasts ~target seconds (or exactly pre_beats_fixed beats before the drop).
    aux (template/song only): beat (from the hook) of the song's second hit; the critical ply (when moves follow it)
    or the latest run-up pop is put exactly there.
    full (--full-game): every ply from move 1 is played (no morphs, no ply faster than ~0.35 s); see fit_full."""
    if full:
        return fit_full(rows, story, beat, pre_beats_fixed, hook_beats, aux, names_beats)
    crit, key, n = story["crit"], story["key"], len(rows)
    g = key - crit - 1
    crit_seg = 4 * math.ceil((3 + 2 * g) / 4)
    find = find_beats(beat)
    if story.get("breath"):                   # song cuts: no puzzle prompt, a short breath before the key move
        crit_seg, find = 2 * g, story["breath"]
    story.pop("anchor", None)
    story["aux_mode"] = None
    if pre_beats_fixed is not None and aux is not None:
        L0 = pre_beats_fixed - find - crit_seg
        ext = L0 - aux
        if g > 0 and 0 <= ext <= 2 * g + 2:          # the critical ply on the 2nd hit, the moves after it spread out
            crit_seg += ext
            story["aux_mode"] = "critical"
        else:
            for p in sorted(story["early_pops"], reverse=True):
                m = crit - 1 - p
                if aux + 3 + 2 * m <= L0 and aux - L0 <= -4:
                    story["anchor"] = (p, aux - L0)
                    story["aux_mode"] = "early pop"
                    break
        if story["aux_mode"] is None:
            print(f"warning: no event fits the second hit at beat {aux} (critical ply at {L0})")
    pos, T = post_layout(n, key, beat)
    rev = 2 * math.ceil(2.5 / beat / 2)
    if pre_beats_fixed is None:              # main mix: room for the loop morph back to the hook (>= 1.8 s of card)
        rev = max(rev, 2 + 2 * math.ceil(1.8 / beat / 2))
    post = T + 4 + rev if post_fixed is None else post_fixed
    tiers = {}
    for i in range(crit):                    # a middlegame move must stay readable: >= 0.4 s
        tiers[i] = "beat" if (rows[i]["class"] == "book" or beat >= 0.4) else "slow"
    for i in range(max(0, crit - 4), crit):
        if rows[i]["class"] != "book":
            tiers[i] = "slow"
    for i in story["early_pops"]:
        tiers[i] = "slow"
    morphs = []

    def total():
        lay = layout_runup(runup_items(rows, story, tiers, morphs), story, rows)
        span = math.ceil(runup_span(lay))
        pre = hook_beats + 2 + span + crit_seg + find
        return pre, pre + post, lay

    def too_long(slack=0.0):
        pre, tot, _ = total()
        return pre > pre_beats_fixed if pre_beats_fixed is not None else tot * beat > target_s + slack

    protected = set(story["early_pops"]) | set(range(max(0, crit - 4), crit))
    if story.get("anchor"):                  # everything between the anchored pop and the critical ply stays readable
        protected |= set(range(story["anchor"][0], crit))
    wc = rows[-1]["color"]

    def interesting(i):                      # the winner's captures / checks / castling and the reply to them
        def own(j):
            if j < 0 or rows[j]["color"] != wc:
                return False
            s_ = rows[j]["san"]
            return "x" in s_ or "+" in s_ or s_.startswith("O-O") or rows[j]["sacrifice"]
        return own(i) or own(i - 1)

    order_book = [i for i in range(crit) if rows[i]["class"] == "book" and i not in protected]
    order_mid = [i for i in range(crit) if rows[i]["class"] != "book" and i not in protected]
    order_plain = [i for i in order_mid if not interesting(i)]
    order_int = [i for i in order_mid if interesting(i)]

    def degrade(group, slack=0.0):
        for i in group:
            if not too_long(slack):
                return
            tiers[i] = {"slow": "beat", "beat": "half"}.get(tiers[i], tiers[i])

    def morph_runs(slack, min_run=6, tiers_ok=("half",)):
        """fluid fast-forward: the EARLIEST run (>= 6) of rapid moves becomes a morph, as short as will do."""
        while too_long(slack):
            runs, cur = [], []
            for i in range(crit):
                in_m = any(a <= i <= b for a, b in morphs)
                if tiers[i] in tiers_ok and not in_m and i not in protected:
                    cur.append(i)
                else:
                    if len(cur) >= min_run:
                        runs.append(cur)
                    cur = []
            if len(cur) >= min_run:
                runs.append(cur)
            if not runs:
                return
            r = runs[0]
            for k in range(min_run, len(r) + 1):
                morphs.append((r[0], r[k - 1]))
                if not too_long(slack) or k == len(r):
                    break
                morphs.pop()
            morphs.sort()

    sl = 0.0 if pre_beats_fixed is not None else 1.5       # a little over target is better than a morph
    degrade(order_book)
    degrade(order_plain)
    degrade(order_plain)
    morph_runs(sl)
    degrade(order_int, sl)
    degrade(order_int, sl)
    morph_runs(sl)
    if pre_beats_fixed is not None and too_long():      # short song intro: drop run-up pops, squeeze the tail too
        anc = story.get("anchor")
        for i in story["early_pops"]:
            if not anc or i != anc[0]:
                tiers[i] = "half"
        story["early_pops"] = [anc[0]] if anc else []
        protected.clear()
        protected.update(range(max(0, crit - 2), crit))
        if anc:
            protected.update(range(anc[0], crit))
        degrade([i for i in range(crit) if not (anc and i in protected)])
        degrade([i for i in range(crit) if not (anc and i in protected)])
        morphs.clear()
        morph_runs(0.0, min_run=4, tiers_ok=("half", "beat"))
    if pre_beats_fixed is not None:          # template: use spare beats for slower middlegame moves first
        for i in reversed(order_mid):
            if tiers[i] in ("beat", "half") and not any(a <= i <= b for a, b in morphs):
                old_t = tiers[i]
                tiers[i] = "slow" if old_t == "beat" else "beat"
                if total()[0] > pre_beats_fixed:
                    tiers[i] = old_t
    if pre_beats_fixed is None:              # too short: slow the middlegame down (latest first)
        for i in reversed(order_mid):
            pre, tot, _ = total()
            if tot * beat >= max(22.0, target_s - 1.5):
                break
            if tiers[i] == "beat":
                tiers[i] = "slow"
                if total()[1] * beat > target_s + 1.5:
                    tiers[i] = "beat"
        if total()[1] * beat < 22.0:          # very short games (< 8 moves): book moves slow down too
            for i in reversed([j for j in range(crit) if rows[j]["class"] == "book"]):
                if total()[1] * beat >= max(22.0, target_s - 1.5):
                    break
                tiers[i] = "slow"
    pre, tot, lay = total()
    return {"tiers": tiers, "morphs": morphs, "lay": lay, "pre": pre, "total": tot, "crit_seg": crit_seg,
            "find": find, "post_pos": pos, "T": T, "rev": rev, "g": g, "aux_mode": story.get("aux_mode")}


# Zoomed shots: every square that matters (from/to of the moving piece, glows, the king, blocked squares) must stay
# fully visible, clear of the eval bar on the left and the frame edges, also during a zoom punch (STYLE4.md
# "Camera clamp"). Pixel bounds at 1080x1920; the board-to-screen mapping is engine4/render.Camera's.
VIEW_L, VIEW_R, VIEW_T, VIEW_B = 96, TH.W - 40, 236, 1600
TOP_HOOK, TOP_CAP, TOP_POP = 500, 440, 580   # px: under the hook caption / a caption / a big pop (y 470)
VIEW_PUNCH = 1.08          # room for a zoom punch around the frame centre
VIEW_PAD = 0.04            # piece shadow / glow bleed around a square (squares)


def fit_view(at, span, rot, pts, max_span=None, top=None):
    """camera centre (and, only if they cannot fit, a wider span) so that the squares centred at pts (board units)
    lie inside the VIEW_* box at rotation rot (degrees); top (px) keeps them below a caption / pop area."""
    W, H = TH.W, TH.H
    max_span = max_span or TH.HOME_SPAN
    r = math.radians(rot)
    c, s_ = math.cos(r), math.sin(r)
    h = 0.5 + VIEW_PAD
    corners = [(x + ox, y + oy) for (x, y) in pts for ox in (-h, h) for oy in (-h, h)]
    # the punch scales the picture about the centre: shrink the allowed box accordingly
    L = W / 2 - (W / 2 - VIEW_L) / VIEW_PUNCH
    R = W / 2 + (VIEW_R - W / 2) / VIEW_PUNCH
    T = H / 2 - (H / 2 - max(VIEW_T, top or 0)) / VIEW_PUNCH
    B = H / 2 + (VIEW_B - H / 2) / VIEW_PUNCH
    cx, cy = float(at[0]), float(at[1])
    for _ in range(3):
        sc = W / span
        us = [c * (px - cx) - s_ * (py - cy) for px, py in corners]
        vs = [s_ * (px - cx) + c * (py - cy) for px, py in corners]
        need = max((max(us) - min(us)) * sc / (R - L), (max(vs) - min(vs)) * sc / (B - T))
        if need <= 1.0 or span >= max_span:
            break
        span = min(max_span, span * need * 1.01)
    for _ in range(12):
        sc = W / span
        X = [W / 2 + (c * (px - cx) - s_ * (py - cy)) * sc for px, py in corners]
        Y = [H / 2 + (s_ * (px - cx) + c * (py - cy)) * sc for px, py in corners]
        dx = (L - min(X)) if min(X) < L else ((R - max(X)) if max(X) > R else 0.0)
        dy = (T - min(Y)) if min(Y) < T else ((B - max(Y)) if max(Y) > B else 0.0)
        if abs(dx) < 0.5 and abs(dy) < 0.5:
            break
        ux, uy = -dx / sc, -dy / sc            # screen shift -> camera centre shift (rotate back)
        cx += c * ux + s_ * uy
        cy += -s_ * ux + c * uy
    return (cx, cy), span


MIN_PLY_S = 0.345      # --full-game: no ply faster than ~0.35 s (two plies per beat only when half a beat >= this)


def fit_full(rows, story, beat, pre_fixed, hook_beats, aux, NB):
    """--full-game: every ply from move 1 is played on the board, on the beat grid: one per beat (two per beat only
    when half a beat still lasts >= MIN_PLY_S, and only if needed to fit); the last 4 non-book plies before the
    critical one and the run-up pops get 2 beats, so the blunder reads. No morphs, no skipped moves.
    Song cuts (pre_fixed): too long -> the slow-downs go first (the last 2 before the critical ply stay), then half
    beats where allowed, else SystemExit (choose a later hit / an earlier start). Spare beats slow the middlegame down
    (latest first). aux = the song's second hit (beats from the hook): the most telling ply that can land exactly on it
    does (move 1 when the hook and the names fit before it, else a run-up pop, a great move, a verdict pill, a
    capture/check ...), with at most a 1-beat pause after it."""
    crit, key, n = story["crit"], story["key"], len(rows)
    g = key - crit - 1
    crit_seg = 4 * math.ceil((3 + 2 * g) / 4)
    find = find_beats(beat)
    if story.get("tight") and g == 0:         # --tight-hold: a short song intro -> 3 beats critical ply + 3 beats find-it
        crit_seg, find = 3, 3
    if story.get("breath"):                   # song cuts: the last ply before the key move, a breath, the drop
        crit_seg, find = 2 * g, story["breath"]
    story["last_gap"] = 1 if story.get("tight") else 2
    story.pop("anchor", None)
    story["aux_mode"] = None
    story["pop_after"] = 2.0                  # a run-up pop keeps the screen 2 beats before the next ply (no overlap)
    pos, T = post_layout(n, key, beat)
    rev = 2 * math.ceil(2.5 / beat / 2)
    if pre_fixed is None:
        rev = max(rev, 2 + 2 * math.ceil(1.8 / beat / 2))
    post = T + 4 + rev
    half_ok = beat * TIER["half"][1] >= (0.5 if story.get("breath") else MIN_PLY_S)   # new cuts: >= 0.5 s per ply
    pops = set(story["early_pops"])
    tiers = {i: "beat" for i in range(crit)}
    near = [i for i in range(max(0, crit - 4), crit) if rows[i]["class"] != "book"]
    for i in near:
        tiers[i] = "slow"
    for i in pops:
        tiers[i] = "slow"

    def total():
        lay = layout_runup(runup_items(rows, story, tiers, []), story, rows)
        span = math.ceil(runup_span(lay))
        return hook_beats + NB + span + crit_seg + find, lay

    def land_of(p):
        return next(l_ for (it, l_, d_) in total()[1] if it[1] == p)

    if pre_fixed is not None:
        steps = [(i, "beat") for i in near[:-2]] + [("pops", None)]
        if half_ok:
            steps += [(i, "half") for i in range(crit) if rows[i]["class"] == "book"]
        steps += [(i, "beat") for i in near[-2:]]
        if story.get("breath"):               # still too long: one beat instead of two around the critical ply
            steps += [("last_gap", None)] + ([("crit_seg", None)] if g else [])
        if half_ok:
            steps += [(i, "half") for i in range(crit) if rows[i]["class"] != "book" and i not in pops]
        for i, t_ in steps:
            if total()[0] <= pre_fixed:
                break
            if i == "last_gap":
                story["last_gap"] = 1
                continue
            if i == "crit_seg":
                crit_seg = g + 1              # the critical ply keeps 2 beats, then one ply per beat
                continue
            if i == "pops":                   # the run-up pops cost a downbeat + a hold: keep only their pills
                for j in pops:
                    tiers[j] = "beat"
                story["early_pops"] = []
                pops.clear()
                continue
            tiers[i] = t_
        if total()[0] > pre_fixed:
            raise SystemExit(f"--full-game: the {crit} plies before the critical one need {total()[0]} beats before the "
                             f"drop at {beat:.3f} s/beat, the window has {pre_fixed}: use a later hit or an earlier start")
    if pre_fixed is not None and aux is not None:
        L0 = pre_fixed - crit_seg - find
        a_rel = aux - L0
        base = dict(tiers)

        def salience(p):
            r = rows[p]
            if p == 0:
                return 6                          # the game starts on the hit
            if p in pops:
                return 5
            if r["class"] in ("brilliant", "great"):
                return 4
            if r["class"] in PILL_CLASSES:
                return 3
            if "x" in r["san"] or "+" in r["san"] or (r["class"] != "book" and rows[p - 1]["class"] == "book"):
                return 2
            return 1
        best = None
        for p in range(crit):
            tiers.clear()
            tiers.update(base)
            story.pop("anchor", None)
            nat = land_of(p)
            for i in [j for j in range(p + 1, crit) if tiers[j] == "slow" and j not in pops and j < crit - 2]:
                if nat >= a_rel:
                    break
                tiers[i] = "beat"
                nat = land_of(p)
            if nat < a_rel:
                continue
            for i in [j for j in reversed(range(p + 1, crit)) if tiers[j] in ("beat", "half")]:
                if nat - a_rel < 1:
                    break
                old = tiers[i]
                tiers[i] = "slow" if old == "beat" else "beat"
                nn = land_of(p)
                if nn < a_rel:
                    tiers[i] = old
                    continue
                nat = nn
            pause = nat - a_rel
            if pause > 1:
                continue
            story["anchor"] = (p, a_rel)
            if total()[0] <= pre_fixed:
                k_ = (salience(p), -pause, -abs(p - crit))
                if best is None or k_ > best[0]:
                    best = (k_, p, dict(tiers))
            story.pop("anchor", None)
        tiers.clear()
        if best:
            tiers.update(best[2])
            story["anchor"] = (best[1], a_rel)
            story["aux_mode"] = "start" if best[1] == 0 else "accent"
            story["aux_score"] = best[0][0]
        else:
            tiers.update(base)
            print(f"warning: no ply fits the second hit at beat {aux}")
    if pre_fixed is not None:                 # spare beats: slower middlegame (latest first), never moving the anchor
        anc = story.get("anchor")
        lim = anc[0] if anc else crit
        for i in reversed([j for j in range(lim) if rows[j]["class"] != "book"]):
            if tiers[i] in ("beat", "half"):
                old = tiers[i]
                tiers[i] = "slow" if old == "beat" else "beat"
                if total()[0] > pre_fixed:
                    tiers[i] = old
    pre, lay = total()
    return {"tiers": tiers, "morphs": [], "lay": lay, "pre": pre, "total": pre + post, "crit_seg": crit_seg,
            "find": find, "post_pos": pos, "T": T, "rev": rev, "g": g, "aux_mode": story.get("aux_mode")}


# ------------------------------------------------------------------ script
class Script:
    def __init__(self):
        self.cues = []         # (abs beat, cue)

    def add(self, at, **cue):
        cue = {"do": cue.pop("do"), **cue}
        self.cues.append((float(at), cue))
        return cue


def words_for(text, beat, extra=0.15):
    return math.ceil((len(text.split()) * WORD_S + extra) / beat * 2) / 2


def build(moves, rows, meta, music, beat, target_s=26.0, template=None):
    n = len(moves)
    bd = boards(moves)
    story = choose_story(moves, rows, meta.get("key_ply"), meta.get("engine_from"))
    key, crit = story["key"], story["crit"]
    ww = story["winner_white"]
    flip = meta.get("orientation", "auto") == "black" or (meta.get("orientation", "auto") == "auto" and not ww)
    win_side, lose_side = ("White", "Black") if ww else ("Black", "White")
    H = 4 if 4 * beat <= 2.0 else 3              # hook ~1.5-1.9 s
    pre_fixed = template["pre"] if template else None
    post_fixed = None
    full = bool(meta.get("full_game"))
    NB = 2                                       # beats of the rewind to move 1 before the first ply lands
    # song cuts: no puzzle prompt, arrow or key-piece glow before the drop, only a breath (STYLE4.md "The Ernst formula")
    breath = 0 if (template is None or meta.get("puzzle") or meta.get("engine_from") is not None) \
        else int(meta.get("breath") or 4)
    story["breath"] = breath
    aux_ = template.get("aux") if template else None
    if full:                                     # whole game: a shorter hook / rewind before moves are skipped
        combos = [(H, 2)] + ([(3, 2)] if H == 4 else []) + [(H, 1)] + ([(3, 1)] if H == 4 else [])
        found, err = None, None
        for H_, NB_ in combos:
            story = choose_story(moves, rows, meta.get("key_ply"), meta.get("engine_from"))
            if meta.get("clean_runup"):              # STYLE4.md "The Ernst formula": pills only, no big run-up pops
                story["early_pops"] = []
            if meta.get("crit_ply") is not None:     # --crit-ply: which ply takes the calm bar before 'find it'
                c_ = meta["crit_ply"]
                if not story["key"] - 6 <= c_ < story["key"] or rows[c_]["color"] == rows[-1]["color"]:
                    raise SystemExit(f"--crit-ply {c_}: must be a loser's ply within 6 plies before the key move")
                story["crit"], story["crit_pop"] = c_, rows[c_]["class"] in POP_CLASSES
            if meta.get("tight"):
                story["tight"] = True
            story["breath"] = breath
            try:
                F_ = fit(rows, story, beat, target_s, pre_beats_fixed=pre_fixed, hook_beats=H_, aux=aux_, full=True,
                         names_beats=NB_)
            except SystemExit as e:
                err = e
                continue
            sc_ = story.get("aux_score", 0)          # with a second hit: the combo whose hit gets the best ply
            if found is None or sc_ > found[4]:
                found = (H_, NB_, F_, story, sc_)
            if aux_ is None:
                break
        if found is None:
            raise err
        H, NB, F, story = found[:4]
        key, crit = story["key"], story["crit"]
    else:
        F = fit(rows, story, beat, target_s, pre_beats_fixed=pre_fixed, hook_beats=H, aux=aux_)
    if not full and pre_fixed is not None and F["pre"] > pre_fixed and H == 4:     # one beat short: a 3-beat hook
        H = 3
        story = choose_story(moves, rows, meta.get("key_ply"), meta.get("engine_from"))
        story["breath"] = breath
        key, crit = story["key"], story["crit"]
        F = fit(rows, story, beat, target_s, pre_beats_fixed=pre_fixed, hook_beats=H,
                aux=template.get("aux") if template else None)
    pos, T, rev = F["post_pos"], F["T"], F["rev"]
    mate_hold = 4                             # beats of CHECKMATE before the review card
    compact = False
    ef = meta.get("engine_from")              # --resigned-mate: plies >= ef are the engine line
    res = ef is not None
    lose_short = (meta["black_short"] if ww else meta["white_short"]).title()
    res_text = meta.get("resign_text") or f"{lose_short} resigned. / Here's the mate {meta.get('resign_pron', 'he')} saw:"
    if res:
        pos, T, res_cap, m_real = resigned_layout(n, key, ef, beat, res_text.replace(" / ", " "))
        if template and T > template["post"] - 4:
            raise SystemExit(f"--resigned-mate: the engine line needs {T + 4} beats after the drop, the song has "
                             f"{template['post']}")
    if template:
        q = template["post"]
        if T > q - 1 and not res:             # squeeze the sequence to one ply per beat
            m = n - 1 - key
            T = 4 * math.ceil(m / 4)
            pos = [min(T, j + 1) for j in range(m)]
            pos[-1] = T
        avail = q - T - 4
        want = rev + (2 if rev * beat - 2 * beat < 2.0 else 0)     # room for the loop morph on slow songs
        left_s = (q - T) * beat + template.get("tail_s", 0.0)     # song left after the mate (to the hard stop)
        if avail * beat >= 2.5:
            rev = min(avail, want)
        elif full and not res and (q - 4) * beat + template.get("tail_s", 0.0) >= 2.2 and n - 1 - key <= 4:
            # --full-game, short song (a template): the mate lands on the bar after the drop (the key move keeps 2
            # beats unless 4 plies follow), CHECKMATE stays up to the end above a compact review card that starts
            # 2 beats after the mate -> both stay readable before the hard stop
            m = n - 1 - key
            T = 4
            pos = {1: [4], 2: [2, 4], 3: [2, 3, 4], 4: [1, 2, 3, 4]}[m]
            if q - T < 4:
                T = max(m, q - 4)
                pos = [min(T, T - m + j + 1) for j in range(m)]
            mate_hold = 2
            rev = q - T - mate_hold
            compact = True
        elif left_s >= 2.2:                   # short song: brief CHECKMATE, then a compact review card
            mate_hold = max(2, math.ceil(0.9 / beat))
            rev = q - T - mate_hold
            compact = rev > 0
            rev = max(rev, 0)
        else:
            rev = 0
    # ---- absolute beats: hook at 0
    span = math.ceil(runup_span(F["lay"]))
    pad = (pre_fixed - F["pre"]) if pre_fixed is not None else 0
    if pad < 0:
        raise SystemExit(f"template pre-drop too short: need {F['pre']} beats, have {pre_fixed}")
    find = F["find"]
    if not F["aux_mode"] and not breath:      # spare whole bars may lengthen the "find it" hold, up to ~4.6 s
        add = min(4 * (pad // 4), max(0, int((FIND_MAX_S / beat - find) // 4) * 4))
        find += add
        pad -= add
    spare_bars = pad // 4 if not F["aux_mode"] else 0      # song cuts: the caller starts the window later instead
    if breath and pad > 2:
        print(f"note: {pad} spare beats before move 1 (the start position stands still): start the song later")
    L0 = H + NB + span + pad                  # critical ply landing
    Fb = L0 + F["crit_seg"]                   # find-it starts
    D = Fb + find                             # the drop
    Dm = D + T                                # checkmate
    REV = Dm + mate_hold
    tail_b = (template.get("tail_s", 0.0) / beat + 0.3) if template and template.get("tail_s") else 0.0   # to the hard stop
    E = REV + rev if rev else (Dm + (template["post"] - T) if template else Dm + 4)
    sc = Script()
    rows_k, mv_k = rows[key], bd[key].parse_san(moves[key])
    kf, kt = chess.square_name(mv_k.from_square), chess.square_name(mv_k.to_square)
    final = bd[-1]
    ksq = chess.square_name(final.king(final.turn))          # the mated king

    def xy(sq):
        return sq_xy(sq, flip)

    def key_(t, at, span_, rot=0.0, ease="inOutSine", sqs=None, top=None):
        if sqs:                                # zoomed keys: the squares that matter stay fully inside the frame
            at, span_ = fit_view(at, span_, rot, [xy(s_) for s_ in sqs], top=top)
        return {"t": t, "at": [round(at[0], 3), round(at[1], 3)], "span": round(span_, 3), "span_v": round(span_, 3),
                "rot": rot, "ease": ease}

    HOMEC = (TH.HOME_CX, TH.HOME_CY)

    def home(t, rot=0.0, zoom=1.0, toward=None, amt=0.0, ease="inOutSine", sqs=None):
        cx, cy = HOMEC
        if toward is not None:
            tx, ty = xy(toward)
            cx, cy = cx + (tx - 4) * amt, cy + (ty - 4) * amt
        return key_(t, (cx, cy), TH.HOME_SPAN / zoom, rot, ease, sqs=sqs)

    def ply_sqs(plies):
        """the squares a viewer has to see while these plies are played: from, to and a checked king."""
        out = []
        for i_ in plies:
            mv_ = bd[i_].parse_san(moves[i_])
            out += [chess.square_name(mv_.from_square), chess.square_name(mv_.to_square)]
            if bd[i_ + 1].is_check():
                out.append(chess.square_name(bd[i_ + 1].king(bd[i_ + 1].turn)))
        return sorted(set(out))

    def mid(*sqs, clamp=(3.0, 5.0)):
        ps = [xy(s) for s in sqs]
        x = sum(p[0] for p in ps) / len(ps)
        y = sum(p[1] for p in ps) / len(ps)
        return (min(max(x, clamp[0]), clamp[1]), min(max(y, 1.6), 6.4))

    hook_c = mid(kf, kt)
    hook_c = (hook_c[0], 4.0 + (hook_c[1] - 4.0) * 0.6)
    hook_k0 = key_(0, hook_c, 7.8, -8, sqs=[kf, kt], top=TOP_HOOK)
    hook_k1 = key_(1, (hook_c[0], hook_c[1] - 0.3), 7.0, -3, "outCubic", sqs=[kf, kt], top=TOP_HOOK)
    # squares the closing shots must keep in view: the mating sequence, the mated king and its blocked squares
    mv_last = bd[-2].parse_san(moves[-1])
    m_from, m_to = chess.square_name(mv_last.from_square), chess.square_name(mv_last.to_square)
    _kk = final.king(final.turn)
    blocked = [chess.square_name(s_) for s_ in chess.SQUARES if chess.square_distance(s_, _kk) == 1
               and final.piece_at(s_) is None and final.is_attacked_by(not final.turn, s_)][:4]
    seq_sqs = [ksq]
    for i_ in range(key + 1, len(moves)):
        mv_ = bd[i_].parse_san(moves[i_])
        seq_sqs += [chess.square_name(mv_.from_square), chess.square_name(mv_.to_square)]
    shots = []

    def shot(name, a, b, cam, dim=0.0, transition="cut", **kw):
        shots.append({"name": name, "a": a, "b": b, "cam": cam, "dim": dim, "transition": transition, **kw})

    # ---------------- hook: flash-forward to the key move
    piece_k = bd[key].piece_type_at(mv_k.from_square)
    short_w = meta["white_short"].title() if ww else meta["black_short"].title()
    if meta.get("hook"):
        hook_text, hl = meta["hook"], [w for w in meta["hook"].split() if w.isupper() and len(w) > 1]
    elif rows_k["class"] == "brilliant" and rows_k["sacrifice"] and piece_k == chess.PAWN:
        hook_text, hl = f"{short_w} found a BRILLIANT sacrifice…", ["BRILLIANT"]   # a pawn capture: the loss is elsewhere
    elif rows_k["class"] == "brilliant" and rows_k["sacrifice"]:
        hook_text, hl = f"{short_w} sacrificed the {PIECE[piece_k]}…", [f"{PIECE[piece_k]}…"]
    elif rows_k["class"] == "great":
        hook_text, hl = "There was only ONE move…", ["ONE"]
    else:
        mn = sure_mate(bd[key], rows_k["eval_before"], ww)
        if breath:
            hook_text, hl = f"{short_w} went for the KING…", ["KING…"]
        elif mn:
            hook_text, hl = f"Mate in {mn}. Can you see it?", [f"{mn}."]
        else:
            hook_text, hl = "Can you see the MATE?", ["MATE?"]
    shot("hook: flash-forward to the key move", 0, H, {"keys": [hook_k0, hook_k1], "drift": {"rot": 0.4, "zoom": 0}},
         dim=0.15, transition="flash", flash=0.25 if full else 0.55)   # full: frame 0 stays readable
    h0 = -round((template.get("lead_s", 0.0) + 0.05) / beat, 3) if (full and template) else 0.0   # song lead-in + a frame: on frame 0
    sc.add(h0, do="eval", cp=rows_k["cp_before"], label=rows_k["eval_before"], of_ply=key)
    sc.add(0, do="kick", strength=0.6)
    hook_for = max(H - 0.3, words_for(hook_text, beat, 0.0))
    sc.add(h0, do="text", text=hook_text, hl=hl, hl_color="brilliant" if rows_k["class"] != "great" else "great",
           **{"for": hook_for - h0}, size=84 if len(hook_text) < 30 else 76,
           instant=True)                     # fully drawn on frame 0 (the thumbnail / first impression)
    sc.add(0, do="glow", sq=kf, color=list(TH.cls_rgb(rows_k["class"] if rows_k["class"] in TH.CLS else "best")),
           intensity=0.8, **{"for": 1.2})
    sc.add(0.6, do="ply", n=key, dur=1.4, style="fly", ease="inQuart", kick=1.1, pill=True, sync="beat")
    sc.add(2, do="flash", color="white", strength=0.55, tau=0.14)
    sc.add(2, do="punch", strength=0.11, sq=kt)
    sc.add(2, do="leak", color=rows_k["class"] if rows_k["class"] in ("brilliant", "great") else "best", dur=2,
           strength=0.5)
    # ---------------- rewind + names
    shot("rewind to move 1", H, H + NB, {"keys": [key_(0, (hook_c[0], hook_c[1] - 0.3), 7.0, -3), home(1, 0.0, ease="inOutCubic")],
                                        "drift": {"rot": 0, "zoom": 0}})
    sc.add(H, do="clear")
    sc.add(H, do="ticker_hide")
    sc.add(H + 0.1, do="goto", fen=chess.STARTING_FEN, dur=1.5 if NB >= 2 else 0.8)
    sc.add(H + 0.4, do="eval", cp=rows[0]["cp_before"], label=rows[0]["eval_before"], of_ply=0)
    names = f"{meta['white_disp']} vs {meta['black_disp']}"
    hl_names = [w for w in names.split() if w not in ("vs", "&")]
    name_for = max(4.3, words_for(names, beat))
    from engine4.ui import _word_width
    nsize = next((z for z in (70, 60, 54, 48) if _word_width(names, z) <= TH.CAPTION_MAXW - 20), 48)  # one line
    n_at = max(H + 0.5, hook_for + 0.15)          # after the hook caption (one headline at a time)
    name_for = max(name_for, words_for(meta["event_disp"], beat) + 0.4)   # a long event line stays readable too
    anc_abs = (story["anchor"][1] + L0) if story.get("anchor") else None
    if F["aux_mode"] == "start":                  # the names stay up until move 1 lands on the song's second hit
        name_for = max(name_for, anc_abs - n_at - 0.25)
    sc.add(n_at, do="text", text=names, hl=hl_names, hl_color="yellow", **{"for": name_for}, size=nsize, glow=False)
    sc.add(n_at + 0.4, do="text", text=meta["event_disp"], **{"for": name_for - 0.4}, size=44,
           y=418 if nsize >= 70 else 410, pop=False)
    cap_free = n_at + name_for + 0.3               # next caption may start here
    # ---------------- run-up
    lay = [(it, land + L0, dur) for (it, land, dur) in F["lay"]]
    first_nonbook = None
    book_end = None
    morph_caps = []
    downbeats_used = set()
    pop_wins = []

    def slot(s0, need, want, end_lim):
        """caption window starting >= s0 that does not overlap a big pop (one headline at a time)."""
        for _ in range(4):
            e = min(s0 + want, end_lim)
            hit = next((w for w in pop_wins if s0 < w[1] and e > w[0]), None)
            if hit is None:
                return (s0, e - s0) if e - s0 >= need else None
            if hit[0] - s0 >= need:
                return s0, hit[0] - s0
            s0 = hit[1]
        return None
    POP_FADE = 0.2 / beat + 0.15            # beats: the pop's fade-out (0.2 s) plus a small gap, done before the next ply lands
    for li, (it, land, dur) in enumerate(lay):
        if it[0] == "morph":
            a, b = it[1], it[2]
            sc.add(land - dur, do="ticker_hide")
            sc.add(land - dur, do="goto", fen=bd[b + 1].fen(), dur=dur, ease="inOutCubic")
            sc.add(land, do="eval", cp=rows[b + 1]["cp_before"], label=rows[b + 1]["eval_before"], of_ply=b + 1)
            morph_caps.append((land - dur, land, rows[b + 1]["move_no"], a, b))
            continue
        i, tier = it[1], it[2]
        r = rows[i]
        cue = {"n": i, "dur": dur}
        if tier == "half":
            cue.update(glow=0, size=0.34, whoosh=False)
        if tier in ("beat", "slow") and r["class"] in PILL_CLASSES:
            cue["pill"] = True
        if i in story["early_pops"]:
            anchored = story.get("anchor") and story["anchor"][0] == i
            cue.update(slam=True, kick=0.9, sync="beat" if anchored else "downbeat")
            # the headline belongs to this ply only: it is gone (fade included) before the next ply lands, so it never
            # sits over a later move's pill (was 2.6 beats -> BLUNDER over the reply's BRILLIANT pill)
            nxt = next((l_ for (it_, l_, d_) in lay[li + 1:]), 0.0)
            pop_for = max(0.6, min(2.6, nxt - land - POP_FADE))
            sc.add(land, do="pop", text=TH.CLS[r["class"]][2], kind=r["class"], **{"for": round(pop_for, 3)})
            pop_wins.append((land - 0.3, land + pop_for + 0.3))
            sc.add(land, do="punch", strength=0.06, sq=chess.square_name(bd[i].parse_san(moves[i]).to_square))
            downbeats_used.add(land)
        elif tier == "slow" and float(land).is_integer():
            cue["sync"] = "beat"
        if story.get("anchor") and story["anchor"][0] == i and i not in story["early_pops"]:
            # --full-game: this ply sits exactly on the song's second hit -> one clear accent (no text)
            cue.update(sync="beat", kick=1.0)
            to_ = chess.square_name(bd[i].parse_san(moves[i]).to_square)
            sc.add(land, do="flash", color="white", strength=0.32, tau=0.16)
            sc.add(land, do="punch", strength=0.09, sq=to_)
            sc.add(land, do="leak", color="great", dur=1.5, strength=0.4)
            downbeats_used.add(land)
        sc.add(land - dur, do="ply", **cue)
        if r["class"] == "book":
            book_end = land
        elif first_nonbook is None:
            first_nonbook = land - dur
    # captions in the run-up (never two at once)
    op = meta.get("opening")
    nbook = sum(1 for r in rows[:crit] if r["class"] == "book")
    if op and nbook >= 4 and book_end is not None:
        txt = op.split(":")[0].strip() + "."
        need = words_for(txt, beat)
        if book_end + 1 - cap_free >= need:
            hw = txt.split()[-1]
            sc.add(cap_free, do="text", text=txt, hl=[hw], hl_color="book", **{"for": book_end + 1 - cap_free},
                   size=70 if len(txt) <= 24 else 60)
            cap_free = book_end + 1.3
    for (t0, t1, mno, a, b) in morph_caps:
        txt = f"Fast-forward to move {mno}…"
        need = words_for(txt, beat)
        s0 = max(t0 - 0.5, cap_free)
        sl_ = slot(s0, need, max(need, t1 + 0.5 - s0), t1 + 2.5)
        if sl_:
            sc.add(sl_[0], do="text", text=txt, hl=[f"{mno}…"], hl_color="yellow", **{"for": sl_[1]}, size=66)
            cap_free = sl_[0] + sl_[1] + 0.3
    if first_nonbook is not None:
        txt = "Now every move gets a verdict."
        need = words_for(txt, beat)
        sl_ = slot(max(first_nonbook, cap_free), need, need + 2, L0 - 2.5)
        if sl_:
            sc.add(sl_[0], do="text", text=txt, hl=["verdict."], hl_color="yellow", **{"for": sl_[1]}, size=68)
            cap_free = sl_[0] + sl_[1] + 0.3
    # small kick pulses on free downbeats of the run-up
    for d in range(int(L0) - 4, int(H + NB), -4):
        if d not in downbeats_used and d >= H + NB + 2 and (anc_abs is None or abs(d - anc_abs) >= 1):
            sc.add(d, do="punch", strength=0.018, tau=0.10)
    # run-up shots
    book_last = book_end if book_end is not None else H + NB
    tail_start = lay[-4][1] - lay[-4][2] - 0.5 if len(lay) >= 4 else H + NB
    tail_start = max(tail_start, H + NB + 0.5)
    cpt = chess.square_name(bd[crit].parse_san(moves[crit]).to_square)
    b1 = min(max(book_last + 0.5, H + NB + 0.5), tail_start)
    shot("book moves", H + NB, b1, {"keys": [home(0), home(1, -2.0, zoom=1.04)], "drift": {"rot": 0, "zoom": 0}})
    if tail_start > b1 + 0.01:
        shot("middlegame", b1, tail_start, {"keys": [home(0, -2.0, zoom=1.04), home(1, 1.5, zoom=1.06, toward=cpt, amt=0.08)],
                                            "drift": {"rot": 0, "zoom": 0}})
    # the camera leans towards the critical square: every square played on (or a checked king) stays in the frame
    sq_tail = ply_sqs([l_[0][1] for l_ in lay[-4:] if l_[0][0] == "ply"]) if full else None
    sq_crit = ply_sqs(range(crit, key)) if full else None
    shot("the engine judges", tail_start, L0 - 1,
         {"keys": [home(0, 1.5, zoom=1.06, toward=cpt, amt=0.08, sqs=sq_tail),
                   home(1, 2.5, zoom=1.12, toward=cpt, amt=0.18, sqs=sq_tail)],
          "drift": {"rot": 0, "zoom": 0}})
    # ---------------- the critical ply on the build's downbeat
    rc = rows[crit]
    cmv = bd[crit].parse_san(moves[crit])
    c_to = chess.square_name(cmv.to_square)
    cc = xy(c_to)
    if full and key - crit - 1 >= 2:          # moves follow the critical ply anywhere on the board: keep it all in view
        crit_end = home(1, 3.0, zoom=1.08, toward=c_to, amt=0.12, ease="inOutCubic", sqs=sq_crit)
    else:
        crit_end = key_(1, (min(max(cc[0], 2.7), 5.3), min(max(cc[1], 2.0), 6.0)), 5.6, 6, "inOutCubic",
                        sqs=[chess.square_name(cmv.from_square), c_to], top=TOP_POP)
    if breath:                                # one slow push-in from the last ply to the drop, no cut in between
        k_now = chess.square_name(bd[key].king(not bd[key].turn))
        fc_ = mid(kf, kt, k_now)
        push = key_(1, fc_, 7.2, -1.5, "inOutSine", sqs=sorted({kf, kt, k_now} | set(ply_sqs([key - 1]))))
        first = home(0, 2.5, zoom=1.12, toward=cpt, amt=0.18, sqs=sq_crit)
        if key - crit - 1 > 0:
            shot("the critical move", L0 - 1, Fb - 1, {"keys": [first, crit_end], "drift": {"rot": 0, "zoom": 0}}, dim=0.1)
            first = {**crit_end, "t": 0, "ease": "inOutSine"}
        shot("the last move before the drop" if key - crit - 1 > 0 else "the critical move, then a breath",
             Fb - 1, D, {"keys": [first, push], "drift": {"rot": 0, "zoom": 0}}, dim=0.1)
    else:
        shot("the critical move", L0 - 1, Fb,
             {"keys": [home(0, 2.5, zoom=1.12, toward=cpt, amt=0.18, sqs=sq_crit), crit_end],
              "drift": {"rot": 0, "zoom": 0}}, dim=0.1)
    if not breath and story["crit_pop"] and bd[crit].is_capture(cmv) and not bd[crit].is_en_passant(cmv):
        victim = PIECE[bd[crit].piece_type_at(cmv.to_square)].lower()
        txt = f"A free {victim}?"
        lead = max(2.0, words_for(txt, beat))       # ends as the BLUNDER pop slams in (one headline at a time)
        if L0 - lead >= cap_free:
            sc.add(L0 - lead, do="text", text=txt, hl=["free"], hl_color="yellow", **{"for": lead}, size=76)
    ccue = {"n": crit, "dur": 1.0, "kick": 0.9, "sync": "downbeat" if (D - L0) % 4 == 0 else "beat"}
    if story["crit_pop"]:
        ccue.update(slam=True, pill=True)
    sc.add(L0 - 1, do="ply", **ccue)
    if story["crit_pop"]:
        sc.add(L0, do="flash", color="red", strength=0.5, tau=0.2)
        sc.add(L0, do="punch", strength=0.07, sq=c_to)
        sub = None
        if F["g"] == 0 and not breath:
            mn = sure_mate(bd[key], rows_k["eval_before"], ww)
            if mn:
                sub = f"MATE IN {mn} FOR {win_side.upper()}"
            elif mate_n(rows_k["eval_before"], ww):
                sub = f"FORCED MATE FOR {win_side.upper()}"
        pop = {"text": TH.CLS[rc["class"]][2], "kind": rc["class"], "for": 2.6 if F["g"] == 0 else 2.0}
        if breath:                            # gone (0.2 s fade included) before the next piece moves
            pop["for"] = round((breath - 1.0 if F["g"] == 0 else 2.0) - 0.2 / beat - 0.1, 3)
            pop["for"] = min(pop["for"], 2.6)
        if sub:
            pop["sub"] = sub
        sc.add(L0, do="pop", **pop)
    else:
        sc.add(L0, do="punch", strength=0.05, sq=c_to)
    gg = key - crit - 1
    if breath:                                # the last reply lands on Fb, where the breath starts
        sp_ = (F["crit_seg"] - 2) / (gg - 1) if gg > 1 else 2.0
    else:
        sp_ = max(2.0, (F["crit_seg"] - 4) / (gg - 1) if gg > 1 else 2.0)   # no dead hold before "<Side> to move"
    for j, i in enumerate(range(crit + 1, key)):            # moves between the critical ply and the key move
        dur_ = 1.0 if sp_ >= 2 or j == 0 else 0.6
        sc.add(L0 + 2 + round(j * sp_) - dur_, do="ply", n=i, dur=dur_, sync="beat",   # a pill only for the big ones here:
               pill=rows[i]["class"] in ("brilliant", "great", "blunder"))         # it would sit under "<Side> to move"
    # ---------------- the last beats before the drop
    if breath:                                # nothing gives the key move away: no caption, arrow, glow or shatter
        sc.add(Fb, do="riser", dur=D - Fb)    # (only in the public sfx version)
        sc.add(D - 1.0, do="ply", n=key, dur=1.0, style="fly", ease="inCubic", kick=1.4, pill=True, slam=True,
               sync="drop", glow_from=0.7)
    else:                                     # find it (build: riser, slow-mo push, speed-ramped key move)
        mn = sure_mate(bd[key], rows_k["eval_before"], ww)
        forced = mate_n(rows_k["eval_before"], ww) is not None
        fc = mid(kf, kt, ksq)
        tc = xy(kt)
        shot(f"{win_side.lower()} to move: find it", Fb, D,
             {"keys": [key_(0, (fc[0], fc[1]), 8.4, -5, sqs=[kf, kt], top=TOP_CAP),
                       key_(1, ((fc[0] + tc[0]) / 2, min(max((fc[1] + tc[1]) / 2, 1.6), 6.4)), 6.6, -2, "inCubic",
                            sqs=[kf, kt], top=TOP_CAP)],
              "drift": {"rot": 0, "zoom": 0}}, dim=0.3, dim_fade=1.0)
        t1 = f"{win_side} to move."
        sc.add(Fb, do="riser", dur=D - Fb)
        if mn:
            t2, hl2, t2s = f"Mate in {mn}. Find it.", [f"{mn}."], f"Mate in {mn}."
        elif forced:
            t2, hl2, t2s = "It's a forced mate. Find it.", ["mate."], "Find the mate."
        elif rows_k["ep_best"] >= 0.9:
            t2, hl2, t2s = "Find the winning move.", ["winning"], "Find the win."
        else:
            t2, hl2, t2s = "Find the best move.", ["best"], "Find the best move."
        t1n, t2n = words_for(t1, beat), words_for(t2, beat)
        s2 = Fb + max(2.3, t1n + 0.1)
        if find <= 4 or s2 + t2n > D - 1.0:       # one-bar hold (slow song) or no room for two readable captions:
            #                                       both lines at once, gone before the key move lands
            tt_ = f"{t1} / {t2s}"
            hl2s = hl2 if t2s.startswith("Mate") else [t2s.split()[-1]]
            if words_for(tt_, beat) > find - 1.0 + 1e-6:
                # one-bar hold at ~100 bpm: two lines would still be on screen when the key move lands -> one line
                tt_ = t2 if words_for(t2, beat) <= find - 1.0 + 1e-6 else t2s
            sc.add(Fb, do="text", text=tt_, hl=hl2s, hl_color="brilliant",
                   **{"for": max(min(find - 1.0, D - 1.6 - Fb), words_for(tt_, beat))}, size=76)
        else:
            sc.add(Fb, do="text", text=t1, **{"for": max(2.25, t1n)}, size=76)
            sc.add(s2, do="text", text=t2, hl=hl2, hl_color="brilliant",
                   **{"for": max(D - 1.6 - s2, words_for(t2, beat))}, size=76)
        sc.add(Fb + 0.5, do="glow", sq=kf, color=list(TH.cls_rgb("great")), intensity=0.75, **{"for": D - Fb - 1.0})
        a0 = max(D - 4.0, Fb + 0.25) if find < 4 else D - 4.0
        sc.add(a0, do="arrow", **{"from": kf, "to": kt}, draw=1.0 if find >= 4 else 0.7, style=list(TH.cls_rgb("brilliant")),
               halo_color=list(TH.cls_rgb("brilliant")), **{"for": D - 1.5 - a0})
        sc.add(D - 1.5, do="shatter")
        sc.add(D - 1.5, do="ply", n=key, dur=1.5, style="fly", ease="inQuart", kick=1.4, pill=True, slam=True, sync="drop")
    # ---------------- the drop
    kc = xy(kt)
    kc = (kc[0], max(kc[1] - 0.05, 0.4))
    for sp_i, rot_i in ((5.6, -6), (3.8, -6), (3.8, -2)):    # the landed key piece stays whole on screen
        kc, _ = fit_view(kc, sp_i, rot_i, [xy(kt)], max_span=sp_i)
    shot("key move on the drop", D, D + 3 if res else (D + (pos[0] if pos else 4) - 1 if pos and pos[0] > 2 else D + 2),
         {"preset": "impact", "at": [round(kc[0], 3), round(kc[1], 3)], "span": [5.6, 3.8],
          "span_v": [5.6, 3.8], "rot": [-6, -2]}, dim=0.15, transition="flash", flash=0.9)
    sc.add(D, do="punch", strength=0.14, sq=kt)
    kcls = rows_k["class"]
    sc.add(D, do="leak", color=kcls if kcls in ("brilliant", "great") else "best", dur=3, strength=0.6)
    sc.add(D, do="sweep", angle=35, dur=1.2, intensity=0.5)
    if kcls in ("brilliant", "great"):
        pop = {"text": TH.CLS[kcls][2], "kind": kcls, "for": 2.6, "sync": "drop"}
        for j_, p_ in enumerate(pos):          # one headline at a time: end before a DOUBLE CHECK caption
            if p_ < 2.9 and len(bd[key + 2 + j_].checkers()) == 2 and key + 1 + j_ != n - 1:
                pop["for"] = max(1.0, p_ - 0.25)
                break
        if full and compact and len(pos) >= 3:     # short song, fast mate: gone before the 2nd reply lands
            pop["for"] = min(pop["for"], max(1.0, pos[1] - 0.25))
        if kcls == "brilliant" and rows_k["sacrifice"]:
            pop["sub"] = f"{PIECE[piece_k]} SACRIFICE" if piece_k != chess.PAWN else "SACRIFICE"
        elif kcls == "great":
            pop["sub"] = "THE ONLY MOVE"
        sc.add(D, do="pop", **pop)
    else:                                     # honest impact pop for a hero that is not brilliant/great
        ip = impact_pop(bd, key, rows_k, piece_k, ww)
        if ip:
            ip.update({"for": 2.6, "sync": "drop"})
            for j_, p_ in enumerate(pos):
                if p_ < 2.9 and len(bd[key + 2 + j_].checkers()) == 2 and key + 1 + j_ != n - 1:
                    ip["for"] = max(1.0, p_ - 0.25)
                    break
            if full and compact and len(pos) >= 3:
                ip["for"] = min(ip["for"], max(1.0, pos[1] - 0.25))
            sc.add(D, do="pop", **ip)
    # ---------------- mating sequence
    seq_a = shots[-1]["b"]
    kz = xy(ksq)
    pop_off = max((at_ + c_["for"] + 0.2 / beat for at_, c_ in sc.cues if c_["do"] == "pop" and abs(at_ - D) < 1e-6),
                  default=D)                       # the drop headline is gone (fade included)
    top_seq = TOP_POP if pop_off > seq_a + 0.1 else None    # until then the replies are played below it
    if res:                                   # the key move stands, the caption, then the engine line (dimmed, ghosted)
        e_first = D + pos[m_real] - 2.25
        if e_first > seq_a + 0.01:
            shot("resigned", seq_a, e_first, {"keys": [home(0, 2, zoom=1.04, toward=kt, amt=0.1),
                                                      home(1, 3, zoom=1.08, toward=ksq, amt=0.12)],
                                             "drift": {"rot": 0, "zoom": 0}}, dim=0.2)
        shot("the engine line", max(e_first, seq_a), Dm,
             {"keys": [key_(0, (min(max(kz[0], 2.5), 5.5), min(max(kz[1] + 0.6, 1.6), 6.4)), 6.6, 3, sqs=seq_sqs),
                       key_(1, (min(max(kz[0], 2.5), 5.5), min(max(kz[1] + 0.4, 1.6), 6.4)), 6.0, 5, sqs=seq_sqs)],
              "drift": {"rot": 0, "zoom": 0}}, dim=0.38, dim_fade=0.6)
        sc.add(D + res_cap[0], do="text", text=res_text, hl=[f"{lose_short}", "resigned.", "mate"], hl_color="yellow",
               **{"for": res_cap[1]}, size=64)
        # the tag comes in only after the caption (and its 0.16 s fade) is gone: one headline at a time
        tag_at = max(e_first + 0.25, D + res_cap[0] + res_cap[1] + 0.25 / beat)
        sc.add(tag_at, do="tag", text="ENGINE LINE · NOT PLAYED", **{"for": Dm - tag_at + mate_hold}, y=262)
    elif Dm > seq_a + 0.01 and len(pos) > 6:     # long king hunt: keep the whole board in view
        shot("the mating sequence", seq_a, Dm, {"keys": [home(0, 3, zoom=1.04), home(1, 5, zoom=1.1, toward=ksq, amt=0.15)],
                                                "drift": {"rot": 0, "zoom": 0}}, dim=0.2)
    elif Dm > seq_a + 0.01:
        shot("the mating sequence", seq_a, Dm,
             {"keys": [key_(0, (min(max(kz[0], 2.5), 5.5), min(max(kz[1] + 0.8, 1.6), 6.4)), 6.0, 4, sqs=seq_sqs,
                            top=top_seq),
                       key_(1, (min(max(kz[0], 2.5), 5.5), min(max(kz[1] + 0.6, 1.6), 6.4)), 5.6, 7, sqs=seq_sqs)],
              "drift": {"rot": 0, "zoom": 0}}, dim=0.2)
    for j, p in enumerate(pos):
        i = key + 1 + j
        land = D + p
        is_mate = i == n - 1
        after = bd[i + 1]
        def dur_of(k_):                       # move duration of the reply k_ (a king leaving a double check at one beat
            wide = pos[k_] - (pos[k_ - 1] if k_ else 0) >= 2          # per ply starts a little later: the arrows read)
            return 1.0 if wide else (0.45 if len(bd[key + 1 + k_].checkers()) == 2 else 0.6)
        cue = {"n": i, "dur": dur_of(j), "sync": ("downbeat" if T % 4 == 0 else "beat") if is_mate else "beat"}
        if res and i >= ef:                   # engine line: ghost arrow first, then the move (no verdict badge)
            mv_e = bd[i].parse_san(moves[i])
            cue.update(engine=True, style="slide", dur=1.0)
            if not float(land).is_integer():
                cue.pop("sync")
            sc.add(land - 1.75, do="arrow", **{"from": chess.square_name(mv_e.from_square),
                                               "to": chess.square_name(mv_e.to_square)}, draw=0.5,
                   style=list(TH.ENGINE_RGB), halo_color=list(TH.ENGINE_RGB), dash=True, **{"for": 2.0})
        if bd[i].is_capture(bd[i].parse_san(moves[i])) and bd[i].piece_type_at(bd[i].parse_san(moves[i]).to_square) == piece_k:
            cue["knock"] = {"speed": 8, "grow": 1.8}
        if rows[i]["class"] in ("brilliant", "great"):
            cue["pill"] = True
            if after.is_check():                  # the label pill goes to the side away from the checked king
                kx_, tx_ = xy(chess.square_name(after.king(after.turn)))[0], \
                    xy(chess.square_name(bd[i].parse_san(moves[i]).to_square))[0]
                if abs(kx_ - tx_) > 0.5:
                    cue["pill_side"] = "left" if kx_ > tx_ else "right"
        if after.is_check():
            cue["kick"] = 1.2 if is_mate else 0.8
        sc.add(land - cue["dur"], do="ply", **cue)
        if len(after.checkers()) == 2 and not is_mate:
            king = chess.square_name(after.king(after.turn))
            # gone as the king starts to move (0.15 s fade included): never an arrow to an empty square
            stay = max(0.2, pos[j + 1] - p - dur_of(j + 1) - 0.09 / beat)
            for k_, csq in enumerate(after.checkers()):
                sc.add(land, do="curve", **{"from": chess.square_name(csq), "to": king}, color="red",
                       bend=0.18 if k_ == 0 else -0.08, draw=round(min(0.5, 0.6 * stay), 3), **{"for": round(stay, 3)})
            sc.add(land, do="flash", color="red", strength=0.4, tau=0.2)
            sc.add(land, do="punch", strength=0.06, sq=chess.square_name(bd[i].parse_san(moves[i]).to_square))
            sc.add(land, do="text", text="DOUBLE CHECK", hl=["DOUBLE", "CHECK"], hl_color="red",
                   **{"for": max(1.9, words_for("DOUBLE CHECK", beat))}, size=84)
    # ---------------- checkmate on a strong downbeat
    mate_at = Dm if T else D + 4
    if not T:                                   # the key move was the mate itself
        shots[-1]["b"] = mate_at
    shot("checkmate", mate_at, E if not rev else REV,
         {"keys": [key_(0, (min(max(kz[0], 2.5), 5.5), min(max(kz[1], 1.4), 6.6)), 4.6, 6,
                        sqs=[ksq, m_to] + blocked, top=TOP_POP),
                   key_(1, (min(max(kz[0], 2.5), 5.5), min(max(kz[1] + 0.6, 1.6), 6.4)), 6.4, 2, "outCubic",
                        sqs=[ksq, m_from, m_to] + blocked, top=TOP_POP)],
          "drift": {"rot": 0, "zoom": 0}}, dim=0.2)
    sc.add(mate_at, do="flash", color="white", strength=0.7, tau=0.18)
    sc.add(mate_at, do="punch", strength=0.10, sq=ksq)
    sc.add(mate_at, do="pop", text="CHECKMATE", kind="mate", **({"sub": "ENGINE LINE"} if res else {}),
           **{"for": mate_hold - 0.2 if rev and not (full and compact) else (E - mate_at - 0.2 + tail_b)}, y=470,
           sync="downbeat" if T % 4 == 0 else "beat")   # full + compact: CHECKMATE stays above the review card
    sc.add(mate_at, do="sfx", name="mate")
    sc.add(mate_at, do="leak", color="best", dur=3, strength=0.4)
    marks = []
    kk = final.king(final.turn)
    for s in chess.SQUARES:
        if chess.square_distance(s, kk) == 1 and final.piece_at(s) is None and final.is_attacked_by(not final.turn, s):
            marks.append(chess.square_name(s))
    if marks:
        sc.add(mate_at + 0.6, do="mark", sq=marks[:4], stagger=0.3,
               **{"for": max(1.0, mate_hold - 1.0) if rev else E - mate_at - 0.8 + tail_b})
    # ---------------- review card + loop back to the hook frame
    if rev:
        loop = 2 if (rev - 2) * beat >= 1.8 else 0
        shot("engine review", REV, E - loop,
             {"keys": [key_(0, (min(max(kz[0], 2.5), 5.5), min(max(kz[1] + 0.6, 1.6), 6.4)), 6.4, 2,
                           sqs=[ksq, m_from, m_to] + blocked, top=TOP_POP),
                       home(1, -1.5, ease="inOutSine")], "drift": {"rot": 0, "zoom": 0}}, dim=0.65, dim_fade=0.8)
        sc.add(REV, do="ticker_hide")
        sc.add(REV, do="clear", what=["badges", "glows", "marks"])
        sc.add(REV, do="evalbar", show=False, fade=0.3)
        rc_ = {"compact": True} if compact else {}
        sc.add(REV + (0.15 if compact else 0.3), do="recap",
               **{"for": rev - (0.15 if compact else 0.3) - (1.2 if loop else 0.0 if compact else 0.2)
                  + (tail_b if compact else 0.0)}, y=1000,
               footer=f"{meta['event_plain']}  ·  Stockfish 17  ·  {TH.CHANNEL}", **rc_,
               **({"upto": ef, "note": f"{lose_short.upper()} RESIGNED  ·  ENGINE LINE NOT COUNTED"} if res else {}))
        if loop:                               # morph back to the hook position + framing: the loop seam
            shot("loop back to the hook", E - loop, E, {"keys": [home(0, -1.5), dict(hook_k0, t=1, ease="inOutCubic")],
                                                         "drift": {"rot": 0, "zoom": 0}}, dim=0.15, dim_fade=1.5)
            sc.add(E - loop, do="goto", fen=bd[key].fen(), dur=1.6, ease="inOutCubic")
            sc.add(E - loop + 0.2, do="evalbar", show=True, fade=0.4)
            sc.add(E - loop + 1.0, do="eval", cp=rows_k["cp_before"], label=rows_k["eval_before"], of_ply=key)
    # ---------------- assemble shots
    shots.sort(key=lambda s: s["a"])
    for a_, b_ in zip(shots, shots[1:]):
        a_["b"] = b_["a"]
    shots[-1]["b"] = E
    out_shots = []
    for s in shots:
        dur = round(s["b"] - s["a"], 4)
        if dur <= 0:
            continue
        d = {"name": s["name"], "dur": dur, "dim": s["dim"], "transition": s["transition"], "cam": s["cam"], "cues": []}
        for k in ("flash", "dim_fade"):
            if k in s:
                d[k] = s[k]
        d["_a"] = s["a"]
        out_shots.append(d)
    for (at, cue) in sorted(sc.cues, key=lambda c: c[0]):
        tgt = out_shots[0]
        for s in out_shots:
            if s["_a"] <= at + 1e-6:
                tgt = s
        cue["at"] = round(at - tgt["_a"], 4)
        tgt["cues"].append({"at": cue.pop("at"), **cue})
    for s in out_shots:
        s.pop("_a")
    info = {"story": story, "fit": {k: F[k] for k in ("pre", "total", "crit_seg", "find", "T", "rev")},
            "beats": {"hook": H, "crit": L0, "find": Fb, "drop": D, "mate": mate_at, "review": REV if rev else None,
                      "end": E}, "tiers": F["tiers"], "morphs": F["morphs"], "aux_mode": F["aux_mode"],
            "aux": template.get("aux") if template else None, "spare_bars": spare_bars if template else 0,
            "compact_review": compact, "full_game": full, "names_beats": NB, "hook_beats": H,
            "engine_from": ef}
    return out_shots, bd[key].fen(), flip, info


# ------------------------------------------------------------------ --style velocity (a creative preset for short, fast songs)
def assemble(shots, sc, E):
    """shot list (abs beats a/b) + Script cues -> script shots with relative cue times (same as build())."""
    shots.sort(key=lambda s: s["a"])
    for a_, b_ in zip(shots, shots[1:]):
        a_["b"] = b_["a"]
    shots[-1]["b"] = E
    out = []
    for s in shots:
        dur = round(s["b"] - s["a"], 4)
        if dur <= 0:
            continue
        d = {"name": s["name"], "dur": dur, "dim": s["dim"], "transition": s["transition"], "cam": s["cam"], "cues": []}
        for k in ("flash", "dim_fade"):
            if k in s:
                d[k] = s[k]
        d["_a"] = s["a"]
        out.append(d)
    for (at, cue) in sorted(sc.cues, key=lambda c: c[0]):
        tgt = out[0]
        for s in out:
            if s["_a"] <= at + 1e-6:
                tgt = s
        cue["at"] = round(at - tgt["_a"], 4)
        tgt["cues"].append({"at": cue.pop("at"), **cue})
    for s in out:
        s.pop("_a")
    return out


def build_velocity(moves, rows, meta, beat, template):
    """--style velocity (STYLE4.md "Velocity preset"): a velocity / speed-ramp edit for a short, fast song.
    Kinetic-type hook over the key position (one word per beat, RGB kick on the last) -> whip-spin rewind -> EVERY ply
    of the game on consecutive beats (move 1 on the song's first hit, the most telling ply exactly on --song-hit2) ->
    near-freeze on the dip before the main hit (dim, slow push, one caption, arrow) -> the key move snaps in on the hit
    (BRILLIANT, flash, punch, RGB split) -> the mate on the next beats with one inverted-colour flash -> CHECKMATE ->
    hard cut to black with one word. Real moves only, every one with its engine badge."""
    n = len(moves)
    bd = boards(moves)
    story = choose_story(moves, rows, meta.get("key_ply"))
    key = story["key"]
    ww = story["winner_white"]
    flip = meta.get("orientation", "auto") == "black" or (meta.get("orientation", "auto") == "auto" and not ww)
    win_side = "White" if ww else "Black"
    D = template["pre"]                       # the main hit (beats from the window start)
    q = template["post"]
    aux = template.get("aux")
    first = template.get("hit1")              # optional first hit (beats): move 1 lands there
    if beat < MIN_PLY_S:
        raise SystemExit(f"--style velocity: a beat lasts {beat:.3f} s < {MIN_PLY_S} s per ply")
    # ---- slots: ply i lands on beat s0 + i (one per beat). The freeze before the hit lasts 4..8 beats.
    def salience(p):
        r = rows[p]
        return (5 if r["class"] in ("brilliant", "great") else 4 if r["class"] in POP_CLASSES else
                3 if r["class"] in PILL_CLASSES else 2 if ("x" in r["san"] or "+" in r["san"]) else 1)
    best = None
    for s0 in range(3, D):
        fz = D - (s0 + key - 1)
        if not 4 <= fz <= 8:
            continue
        sc_ = 0.0
        if aux is not None and 0 <= aux - s0 < key:
            sc_ += 10 * salience(aux - s0)
        if first is not None and s0 == first:
            sc_ += 8
        sc_ -= abs(fz - 6) * 0.5
        if best is None or sc_ > best[0]:
            best = (sc_, s0, fz)
    if best is None:
        raise SystemExit(f"--style velocity: {key} plies before the key move do not fit {D} beats before the hit "
                         "(one ply per beat, a 4-8 beat freeze, >= 3 beats of hook)")
    _, s0, fz = best
    acc_ply = (aux - s0) if (aux is not None and 0 <= aux - s0 < key) else None
    L = s0 + key - 1                          # last run-up landing
    m = n - 1 - key
    post = [2 * (j + 1) for j in range(m)] if 2 * m + 3 <= q else [j + 1 for j in range(m)]
    T = post[-1] if post else 0
    mate_at = D + T if m else D
    black_at = mate_at + 3 if mate_at + 3 <= D + q - 1 else D + q - 1
    E = D + q + template.get("tail_s", 0.0) / beat
    sc = Script()
    shots = []

    def xy(sq):
        return sq_xy(sq, flip)

    def key_(t, at, span_, rot=0.0, ease="inOutSine", sqs=None, top=None):
        if sqs:
            at, span_ = fit_view(at, span_, rot, [xy(s_) for s_ in sqs], top=top)
        return {"t": t, "at": [round(at[0], 3), round(at[1], 3)], "span": round(span_, 3), "span_v": round(span_, 3),
                "rot": rot, "ease": ease}

    def home(t, rot=0.0, zoom=1.0, ease="inOutSine"):
        return key_(t, (TH.HOME_CX, TH.HOME_CY), TH.HOME_SPAN / zoom, rot, ease)

    def shot(name, a, b, cam, dim=0.0, transition="cut", **kw):
        shots.append({"name": name, "a": a, "b": b, "cam": cam, "dim": dim, "transition": transition, **kw})

    rows_k = rows[key]
    mv_k = bd[key].parse_san(moves[key])
    kf, kt = chess.square_name(mv_k.from_square), chess.square_name(mv_k.to_square)
    final = bd[-1]
    ksq = chess.square_name(final.king(final.turn))
    piece_k = bd[key].piece_type_at(mv_k.from_square)
    mn = sure_mate(bd[key], rows_k["eval_before"], ww)
    # ---- hook: kinetic words over the key position (frame 0 readable), one per beat
    h0 = -round((template.get("lead_s", 0.0) + 0.05) / beat, 3)
    words = meta.get("hook_words") or ["POV:", "you're the", "ENGINE."]
    hc = ((xy(kf)[0] + xy(kt)[0]) / 2, (xy(kf)[1] + xy(kt)[1]) / 2)
    shot("hook: kinetic type", 0, s0 - 1,
         {"keys": [key_(0, hc, 7.4, -6, sqs=[kf, kt], top=TOP_HOOK), key_(1, hc, 6.2, 4, "inOutCubic", sqs=[kf, kt],
                                                                          top=TOP_HOOK)],
          "drift": {"rot": 0, "zoom": 0}}, dim=0.35)
    sc.add(h0, do="eval", cp=rows_k["cp_before"], label=rows_k["eval_before"], of_ply=key)
    wb = s0 - 1                                # beats available for the words before the whip
    step = max(1, wb // len(words))           # one word (group) per beat, the last one holds until the whip
    for j, w in enumerate(words):
        at = h0 if j == 0 else float(j * step)
        last = j == len(words) - 1
        end = wb - 0.1 if last else (j + 1) * step - 0.45      # gone (0.16 s fade) before the next word
        sz = 150 if len(w) <= 7 else 118
        sc.add(at, do="text", text=w, hl=[w] if last else [], hl_color="brilliant", size=sz if last else int(sz * 0.8),
               instant=j == 0, **{"for": max(0.6 / beat, end - at)}, y=780)
        sc.add(max(0, at), do="punch", strength=0.05 if not last else 0.10, sq=kt)
        if last:
            sc.add(at, do="rgb", strength=14, tau=0.25, **{"for": 1.2})
            sc.add(at, do="kick", strength=0.8)
    # ---- whip-spin rewind to move 1 (one beat)
    shot("whip rewind", s0 - 1, s0, {"keys": [key_(0, hc, 6.2, 4), home(1, -360.0, ease="outExpo")],
                                     "drift": {"rot": 0, "zoom": 0}}, dim=0.1)
    sc.add(s0 - 1, do="goto", fen=chess.STARTING_FEN, dur=0.8, ease="inOutCubic")
    sc.add(s0 - 1, do="eval", cp=rows[0]["cp_before"], label=rows[0]["eval_before"], of_ply=0)
    # ---- run-up: every ply on its beat, sway camera, a small kick on every downbeat
    cpt = chess.square_name(bd[max(0, key - 1)].parse_san(moves[max(0, key - 1)]).to_square)
    seg = 8
    a_ = s0
    k_ = 0
    while a_ < L + 1:
        b_ = min(a_ + seg, L + 1)
        r0, r1 = (-3.0, 3.0) if k_ % 2 == 0 else (3.0, -3.0)
        z0, z1 = (1.0, 1.05) if k_ % 2 == 0 else (1.05, 1.0)
        shot(f"flicker {k_}", a_, b_, {"keys": [home(0, r0, z0), home(1, r1, z1)], "drift": {"rot": 0, "zoom": 0}},
             transition="cut")
        a_ = b_
        k_ += 1
    for i in range(key):
        land = s0 + i
        r = rows[i]
        cue = {"n": i, "dur": 0.55, "sync": "beat", "whoosh": False}
        if r["class"] in ("brilliant", "great", "blunder", "mistake", "miss"):
            cue["pill"] = True
        if i == acc_ply or (first is not None and i == 0 and land == first):
            to_ = chess.square_name(bd[i].parse_san(moves[i]).to_square)
            cue.update(kick=1.0)
            sc.add(land, do="flash", color="white", strength=0.32, tau=0.16)
            sc.add(land, do="punch", strength=0.09, sq=to_)
            sc.add(land, do="rgb", strength=10, tau=0.18, **{"for": 0.8})
            sc.add(land, do="leak", color="brilliant" if r["class"] == "brilliant" else "great", dur=1.5, strength=0.4)
        elif land % 4 == 0:
            sc.add(land, do="punch", strength=0.025, tau=0.10)
        sc.add(land - 0.55, do="ply", **cue)
    names = f"{meta['white_disp']} vs {meta['black_disp']}"
    n_for = max(words_for(names, beat), 2.6 / beat)
    sc.add(s0 + 0.2, do="text", text=names, hl=[w for w in names.split() if w not in ("vs", "&")], hl_color="yellow",
           **{"for": n_for}, size=58, glow=False)
    sc.add(s0 + 0.5, do="text", text=meta["event_disp"], **{"for": n_for - 0.3}, size=42, y=410, pop=False)
    # ---- freeze: the music dips -> everything slows down, one caption, arrow, speed-ramped key move
    F0 = L + 1
    shot("freeze", F0, D, {"keys": [home(0, 0.0, 1.0), key_(1, ((xy(kf)[0] + xy(kt)[0]) / 2, (xy(kf)[1] + xy(kt)[1]) / 2),
                                                             6.0, -3, "inCubic", sqs=[kf, kt], top=TOP_CAP)],
                           "drift": {"rot": 0, "zoom": 0}}, dim=0.45, dim_fade=1.5)
    t2 = f"Mate in {mn}. Find it." if mn else f"{win_side} to move. Find it."
    sc.add(F0, do="text", text=t2, hl=[f"{mn}."] if mn else ["it."], hl_color="brilliant",
           **{"for": max(D - 1.0 - F0, words_for(t2, beat))}, size=84)
    if F0 + max(D - 1.0 - F0, words_for(t2, beat)) > D - 0.4:
        raise SystemExit("--style velocity: the freeze is too short for its caption")
    sc.add(F0, do="riser", dur=D - F0)
    sc.add(F0 + 0.5, do="glow", sq=kf, color=list(TH.cls_rgb("great")), intensity=0.75, **{"for": D - F0 - 1.0})
    sc.add(D - min(3.0, fz - 1), do="arrow", **{"from": kf, "to": kt}, draw=1.0, style=list(TH.cls_rgb("brilliant")),
           halo_color=list(TH.cls_rgb("brilliant")), **{"for": min(3.0, fz - 1) - 0.6})
    sc.add(D - 1.5, do="shatter")
    sc.add(D - 1.5, do="ply", n=key, dur=1.5, style="fly", ease="inQuart", kick=1.4, pill=True, slam=True, sync="drop")
    # ---- the hit
    kc = xy(kt)
    for sp_i, rot_i in ((5.6, -6), (3.8, -6), (3.8, -2)):
        kc, _ = fit_view(kc, sp_i, rot_i, [xy(kt)], max_span=sp_i)
    shot("snap: key move on the hit", D, D + 2, {"preset": "impact", "at": [round(kc[0], 3), round(kc[1], 3)],
                                                 "span": [5.6, 3.8], "span_v": [5.6, 3.8], "rot": [-6, -2]},
         dim=0.1, transition="flash", flash=0.9)
    sc.add(D, do="punch", strength=0.16, sq=kt)
    sc.add(D, do="rgb", strength=22, tau=0.22, **{"for": 1.5})
    sc.add(D, do="leak", color=rows_k["class"] if rows_k["class"] in ("brilliant", "great") else "best", dur=3,
           strength=0.6)
    sc.add(D, do="sweep", angle=35, dur=1.2, intensity=0.5)
    if rows_k["class"] in ("brilliant", "great"):
        pop = {"text": TH.CLS[rows_k["class"]][2], "kind": rows_k["class"], "for": max(1.0, (post[0] if post else 2) - 0.25),
               "sync": "drop"}
        if rows_k["class"] == "brilliant" and rows_k["sacrifice"]:
            pop["sub"] = f"{PIECE[piece_k]} SACRIFICE" if piece_k != chess.PAWN else "SACRIFICE"
        sc.add(D, do="pop", **pop)
    else:                                     # honest impact pop (builder rule, STYLE4.md "Batch 4 fixes")
        ip = impact_pop(bd, key, rows_k, piece_k, rows_k["color"] == "white")
        if ip:
            ip.update({"for": max(1.0, (post[0] if post else 2) - 0.25), "sync": "drop"})
            sc.add(D, do="pop", **ip)
    # ---- the mate
    seq_sqs = [ksq] + [chess.square_name(getattr(bd[i].parse_san(moves[i]), a)) for i in range(key + 1, n)
                       for a in ("from_square", "to_square")]
    kz = xy(ksq)
    if m:
        shot("mating sequence", D + 2, mate_at,
             {"keys": [key_(0, (min(max(kz[0], 2.5), 5.5), min(max(kz[1] + 0.6, 1.6), 6.4)), 6.0, 4, sqs=seq_sqs),
                       key_(1, (min(max(kz[0], 2.5), 5.5), min(max(kz[1] + 0.5, 1.6), 6.4)), 5.4, 7, sqs=seq_sqs)],
              "drift": {"rot": 0, "zoom": 0}}, dim=0.15)
    for j, p in enumerate(post):
        i = key + 1 + j
        is_mate = i == n - 1
        cue = {"n": i, "dur": 0.8 if p - (post[j - 1] if j else 0) >= 2 else 0.55, "sync": "beat"}
        if bd[i].is_capture(bd[i].parse_san(moves[i])) and bd[i].piece_type_at(bd[i].parse_san(moves[i]).to_square) == piece_k:
            cue["knock"] = {"speed": 8, "grow": 1.8}
        if bd[i + 1].is_check():
            cue["kick"] = 1.2 if is_mate else 0.8
        sc.add(D + p - cue["dur"], do="ply", **cue)
    blocked = [chess.square_name(s_) for s_ in chess.SQUARES if chess.square_distance(s_, final.king(final.turn)) == 1
               and final.piece_at(s_) is None and final.is_attacked_by(not final.turn, s_)][:4]
    shot("checkmate", mate_at, black_at,
         {"keys": [key_(0, (min(max(kz[0], 2.5), 5.5), min(max(kz[1], 1.4), 6.6)), 4.8, 6, sqs=[ksq] + blocked,
                        top=TOP_POP),
                   key_(1, (min(max(kz[0], 2.5), 5.5), min(max(kz[1] + 0.4, 1.6), 6.4)), 5.8, 2, "outCubic",
                        sqs=[ksq] + blocked, top=TOP_POP)], "drift": {"rot": 0, "zoom": 0}}, dim=0.2)
    sc.add(mate_at, do="invert", strength=0.85, tau=0.16, **{"for": 0.6})      # one inverted-colour flash
    sc.add(mate_at, do="punch", strength=0.12, sq=ksq)
    sc.add(mate_at, do="pop", text="CHECKMATE", kind="mate", **{"for": black_at - mate_at - 0.15}, y=470,
           sync="beat")
    sc.add(mate_at, do="sfx", name="mate")
    if blocked:
        sc.add(mate_at + 0.5, do="mark", sq=blocked, stagger=0.25, **{"for": black_at - mate_at - 0.5})
    # ---- hard cut to black, one word
    shot("hard cut to black", black_at, E, {"keys": [home(0, 0), home(1, 0)], "drift": {"rot": 0, "zoom": 0}})
    word = meta.get("end_word") or "GG."
    sc.add(black_at, do="blackout", text=word, **{"for": E - black_at + 1.0}, sync="beat")
    sc.add(black_at, do="ticker_hide")
    out = assemble(shots, sc, E)
    info = {"story": story, "style": "velocity", "beats": {"hook": s0 - 1, "first_ply": s0, "accent_ply": acc_ply,
                                                          "freeze": F0, "drop": D, "mate": mate_at,
                                                          "blackout": black_at, "end": E},
            "freeze_beats": fz, "full_game": True, "aux": aux}
    return out, bd[key].fen(), flip, info


def game_block(meta, moves, rows):
    g = {"white": meta["white"], "black": meta["black"], "white_short": meta["white_short"],
         "black_short": meta["black_short"], "event": meta["event_plain"], "result": meta["result"],
         "start_fen": chess.STARTING_FEN, "moves": moves, "classes": rows}
    if meta.get("engine_from") is not None:   # --resigned-mate: moves[engine_from:] were never played
        g.update(engine_from=meta["engine_from"], resigned=meta["resigned"], engine_mate_in=meta["engine_mate_in"],
                 engine_depth=ENGINE_DEPTH)
    return g


def pick_track(arg, sid):
    man = json.loads(MANIFEST.read_text())
    tracks = man["tracks"]
    if arg:
        p = Path(arg)
        for t in tracks:
            if t["name"] == arg or Path(t["file"]).name == p.name:
                return t, man
        if p.exists():                        # any other wav: analyse it like a template, but keep it public
            return {"name": p.stem, "file": str(p.resolve().relative_to(ROOT)) if ROOT in p.resolve().parents else str(p),
                    "bpm": None}, man
        raise SystemExit(f"music {arg}: not in the manifest and not a file")
    for t in tracks:
        if sid in t.get("used_by", []):
            return t, man
    for t in tracks:
        if t.get("check", {}).get("ok") and not t.get("used_by"):
            return t, man
    raise SystemExit("every manifest track is used already: generate more with tools/music4.py or pass --music")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--white", required=True)
    ap.add_argument("--black", required=True)
    ap.add_argument("--event", required=True, help='"<place> <year>", e.g. "Paris 1858"')
    ap.add_argument("--white-short")
    ap.add_argument("--white-disp", help="name in the 'White vs Black' caption (default: the last word of --white)")
    ap.add_argument("--black-disp", help="name in the 'White vs Black' caption (default: the last word of --black)")
    ap.add_argument("--black-short")
    ap.add_argument("--music", help="original track: manifest name or wav (default: the next unused manifest track)")
    ap.add_argument("--template", action="append", default=[], help="third-party song (private render), repeatable")
    ap.add_argument("--template-drop", type=float, help="drop time (s) in the template if detection is wrong")
    ap.add_argument("--song", help="external (third-party) song: the private cut goes to out4/private/<id>-<song-name>.mp4,"
                                   " silent + sfx versions of the same cut to out4/")
    ap.add_argument("--song-name", help="slug for the song (default: file stem)")
    ap.add_argument("--song-hit", type=float, help="main hit (s, song time): the key move lands on the beat nearest to it")
    ap.add_argument("--song-start", type=float, help="window start (s); default: chosen so the cut is ~--target long")
    ap.add_argument("--song-start-exact", action="store_true",
                    help="start on the beat nearest to --song-start instead of the nearest bar line (counted back from"
                         " the hit): for songs whose first bars are near-silent (start at the first musical onset)")
    ap.add_argument("--song-end", type=float, help="window end (s): the cut ends on a beat before it")
    ap.add_argument("--song-stop", type=float, help="hard stop (s): the cut is held to exactly this point (template end)")
    ap.add_argument("--song-hit2", type=float, help="an earlier hit (s, song time): the critical ply (when moves follow"
                                                    " it) or the latest run-up pop lands on the beat nearest to it")
    ap.add_argument("--full-game", action="store_true",
                    help="show the WHOLE game up to the key move: every ply from move 1 on the beat grid (one per beat,"
                         " never faster than ~0.35 s, slower before the blunder), no fast-forward morphs; song ids get"
                         " a -full suffix (STYLE4.md 'Full-game cuts')")
    ap.add_argument("--key-ply", type=int, help="override the key move (0-based ply index, must be the winner's)")
    ap.add_argument("--crit-ply", type=int, help="--full-game: override the critical ply (default: the loser's worst error "
                    "in the 6 plies before the key move); the ply right before the key move keeps one move per beat")
    ap.add_argument("--clean-runup", action="store_true",
                    help="--full-game: no MISTAKE/BLUNDER headline pops before the critical ply (the pills stay)")
    ap.add_argument("--tight-hold", action="store_true",
                    help="--full-game, short song intro: 3 beats for the critical ply and 3 for 'find it' (normally 4 + 4)")
    ap.add_argument("--breath", type=int, choices=[3, 4], default=4,
                    help="song cuts: beats from the opponent's last move to the key move on the drop (no puzzle prompt)")
    ap.add_argument("--puzzle", action="store_true",
                    help="song cuts: the old 'White to move / Find it' caption + arrow + glow before the drop (off since "
                         "2026-12-21: the owner does not want it)")
    ap.add_argument("--build-lift", help="song cuts with a quiet intro (< -17 LUFS): the song +N dB (max 6) up to the "
                                         "drop, volume only; 'N' or 'first,last' (first frame, just before the drop)")
    ap.add_argument("--resigned-mate", action="store_true",
                    help="the game ended by resignation: play every real move, then a caption '<Loser> resigned. Here's"
                         " the mate he saw:' and Stockfish's forced mate (<= 6), marked as an ENGINE LINE (dashed ghost"
                         " arrows, no verdict badges, dashed ticker, tag); the review card counts the real moves only")
    ap.add_argument("--style", choices=["mix", "velocity"], default="mix",
                    help="velocity: creative preset for short fast songs (kinetic hook, every ply on its beat, freeze on "
                         "the dip, snap on the hit, inverted mate flash, cut to black; STYLE4.md 'Velocity preset')")
    ap.add_argument("--song-hit1", type=float, help="velocity: an early hit (s): move 1 lands there if it fits")
    ap.add_argument("--hook-words", help="velocity: hook words, '|' separated (default 'POV:|you're the|ENGINE.')")
    ap.add_argument("--end-word", help="velocity: the one word on black at the end (default 'GG.')")
    ap.add_argument("--resign-text", help="override the resignation caption (' / ' = line break)")
    ap.add_argument("--resign-pron", default="he", help="pronoun in the default resignation caption")
    ap.add_argument("--source", help="URL of the verifiable source of the PGN (stored in build_info.source)")
    ap.add_argument("--no-main", action="store_true", help="only write the --song / --template scripts")
    ap.add_argument("--hook", help="override the hook caption")
    ap.add_argument("--orientation", choices=["auto", "white", "black"], default="auto")
    ap.add_argument("--target", type=float, default=26.0, help="target length in seconds (22-30)")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--draft", action="store_true", help="with --render: 540x960 drafts")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    moves = parse_moves(a.pgn, need_mate=not a.resigned_mate)
    eng_info = None
    if a.resigned_mate:
        line, mate_in, winner_white = engine_mate_line(moves)
        print(f"engine line (Stockfish 17, depth {ENGINE_DEPTH}): mate in {mate_in} for "
              f"{'White' if winner_white else 'Black'}: {' '.join(line)}")
        eng_info = (len(moves), mate_in, winner_white)
        moves = moves + line
    rows = C.analyse_game(chess.STARTING_FEN, moves, depth=20, multipv=4)
    tab = C.table(rows, f"{a.white} vs {a.black}, {a.event} -- Stockfish 17, depth 20, MultiPV 4, Threads 1 "
                        "(engine4/classify.py; model in STYLE4.md)")
    (ROOT / "build" / "style4").mkdir(parents=True, exist_ok=True)
    (ROOT / "build" / "style4" / f"classify_{a.id}.txt").write_text(tab)
    print(tab)

    def short(name):
        return re.split(r"[ /]", name.split("/")[0].strip())[-1].upper()

    ev = a.event.strip()
    m = re.match(r"^(.*?)[ ,]+(\d{4})$", ev)
    final_white_wins = rows[-1]["color"] == "white"
    meta = {"white": a.white, "black": a.black, "white_short": a.white_short or short(a.white),
            "black_short": a.black_short or short(a.black), "event_plain": ev,
            "event_disp": f"{m.group(1)} · {m.group(2)}" if m else ev, "result": "1-0" if final_white_wins else "0-1",
            "white_disp": a.white_disp or (a.white.split()[-1] if " " in a.white and "/" not in a.white
                                           else a.white.replace(" / ", " & ")),
            "black_disp": a.black_disp or (a.black.split()[-1] if " " in a.black and "/" not in a.black
                                           else a.black.replace(" / ", " & ")),
            "hook": a.hook, "orientation": a.orientation, "opening": opening_name(moves, rows), "key_ply": a.key_ply,
            "full_game": a.full_game, "clean_runup": a.clean_runup, "crit_ply": a.crit_ply, "tight": a.tight_hold,
            "breath": a.breath, "puzzle": a.puzzle}
    if eng_info:
        meta.update(engine_from=eng_info[0], engine_mate_in=eng_info[1], resign_text=a.resign_text,
                    resign_pron=a.resign_pron, resigned="black" if eng_info[2] else "white")
    scripts = []
    from engine2 import musicsync as MS
    if a.no_main:
        trk = None
    # ---------------- main edit on an original track
    trk, man = pick_track(a.music, a.id) if not a.no_main else (None, None)
    if trk is not None:
        tpath = ROOT / trk["file"]
        if not trk.get("bpm"):
            an = MS.analyse(tpath)
            trk["bpm"] = round(an["tempo"], 3)
        bpm = float(trk["bpm"])
        shots, fen, flip, info = build(moves, rows, meta, trk, 60.0 / bpm, a.target)
        if trk.get("drop_beat") is not None and info["beats"]["drop"] > trk["drop_beat"]:
            raise SystemExit(f"track {trk['name']}: drop at beat {trk['drop_beat']} but the edit needs {info['beats']['drop']}"
                             " beats before it (lower --target)")
        sc = {"id": a.id, "title": f"{a.white} vs {a.black}, {ev} (Stil 4 mix)", "fen": fen,
              "orientation": "black" if flip else "white", "bpm": bpm, "seed": 9,
              "eval_start": {"cp": rows[0]["cp_before"], "label": rows[0]["eval_before"]},
              "music": trk["file"], "build_info": info, "game": game_block(meta, moves, rows), "shots": shots}
        scripts.append((sc, None))
        # record the track as used by this id
        for t in man["tracks"]:
            if t["name"] == trk["name"]:
                t.setdefault("used_by", [])
                if a.id not in t["used_by"]:
                    t["used_by"].append(a.id)
        if any(t["name"] == trk["name"] for t in man["tracks"]):
            MANIFEST.write_text(json.dumps(man, indent=1))
    # ---------------- private template cuts
    for k, tp in enumerate(a.template):
        an = MS.analyse(tp)
        if a.template_drop is not None:
            import numpy as np
            an["drop"] = int(np.argmin(np.abs(an["beats"] - a.template_drop)))
            an["drop_time"] = float(an["beats"][an["drop"]])
        import numpy as np
        k0 = int(np.searchsorted(an["beats"], -1e-6))
        pre = an["drop"] - k0
        post = len(an["beats"]) - 1 - an["drop"]
        tb = 60.0 / an["tempo"]
        shots_t, fen_t, flip_t, info_t = build(moves, rows, meta, None, tb, a.target, template={"pre": pre, "post": post})
        tid = f"{a.id}-template" + (str(k + 1) if len(a.template) > 1 else "")
        sct = {"id": tid, "title": f"{a.white} vs {a.black} -- cut to a song template (private)", "fen": fen_t,
               "orientation": "black" if flip_t else "white", "bpm": round(an["tempo"], 3), "seed": 9,
               "eval_start": {"cp": rows[0]["cp_before"], "label": rows[0]["eval_before"]},
               "music_fit": {"start": 0.0, "drop": an["drop_time"], "to_end": True, "sparse_sfx": True,
                             "as_mastered": True},
               "build_info": info_t, "game": game_block(meta, moves, rows), "shots": shots_t}
        scripts.append((sct, tp))
    # ---------------- external song with a window + main hit (private cut; public silent/sfx of the same cut)
    if a.song:
        import numpy as np
        an = MS.analyse(a.song)
        bts = an["beats"]
        if a.song_hit is None:
            raise SystemExit("--song needs --song-hit (seconds)")
        hit = int(np.argmin(np.abs(bts - a.song_hit)))
        stop = a.song_stop if a.song_stop is not None else (a.song_end if a.song_end is not None else an["duration"])
        last = int(np.searchsorted(bts, stop - 0.05, side="right")) - 1
        post = last - hit
        tb = 60.0 / an["tempo"]
        kfirst = int(np.searchsorted(bts, 0.0))
        if a.song_start is not None:           # nearest bar line (counted back from the hit) to the requested start
            kreq = int(np.argmin(np.abs(bts - a.song_start)))
            k0 = hit - 4 * int(round((hit - kreq) / 4))
            if a.song_start_exact:             # start on the beat nearest to --song-start (e.g. the first musical onset)
                k0 = kreq
            if a.song_start <= bts[kfirst] + 1e-3:   # "--song-start 0": the whole song from its first beat
                k0 = kfirst
        else:                                  # natural pre-drop length for the target, cut into the song before the hit
            _, _, _, inf0 = build(moves, rows, meta, None, tb, a.target)
            k0 = hit - 4 * int(np.ceil(inf0["beats"]["drop"] / 4))
        if k0 < kfirst:                        # not enough song before the hit: start with the song itself
            k0 = kfirst
        tail_s = max(0.0, float(stop - bts[last])) if a.song_stop is not None else 0.0

        def tpl(k0_):
            t_ = {"pre": hit - k0_, "post": post, "tail_s": tail_s,
                  "lead_s": float(bts[k0_]) if (k0_ == kfirst and bts[k0_] < 0.6) else 0.0}   # song before beat 0
            if a.song_hit2 is not None:
                t_["aux"] = int(np.argmin(np.abs(bts - a.song_hit2))) - k0_
            if a.song_hit1 is not None:
                t_["hit1"] = int(np.argmin(np.abs(bts - a.song_hit1))) - k0_
            return t_
        if a.style == "velocity":
            if a.song_start is None:
                raise SystemExit("--style velocity needs --song-start")
            meta.update(hook_words=a.hook_words.split("|") if a.hook_words else None, end_word=a.end_word)
            shots_s, fen_s, flip_s, info_s = build_velocity(moves, rows, meta, tb, tpl(k0))
            info_s.setdefault("spare_bars", 0)
        else:
            shots_s, fen_s, flip_s, info_s = build(moves, rows, meta, None, tb, a.target, template=tpl(k0))
        if a.song_start is None and info_s["spare_bars"] > 0:      # no empty bars: start the window later instead
            k0 += 4 * info_s["spare_bars"]
            shots_s, fen_s, flip_s, info_s = build(moves, rows, meta, None, tb, a.target, template=tpl(k0))
        pre = hit - k0
        slug = a.song_name or Path(a.song).stem
        if a.style == "velocity":
            slug += "-velocity"
        elif a.full_game and not slug.endswith("-full"):
            slug += "-full"
        mf = {"start": float(bts[k0]), "drop": float(bts[hit]),   # unrounded: the start must not round past its beat
               "sparse_sfx": True, "as_mastered": True, "constant_gain": True}   # the song is never ducked or cut
        if a.build_lift:
            bl = [float(v) for v in a.build_lift.split(",")]
            if not all(0 < v <= 6 for v in bl) or len(bl) > 2:
                raise SystemExit("--build-lift: 0 < dB <= 6")
            mf["build_lift_db"] = bl if len(bl) == 2 else bl[0]
        if k0 == kfirst and bts[k0] < 0.6:      # window = whole song (template): keep its first fraction of a beat too
            mf["start"] = 0.0
        if a.song_stop is not None:
            mf["end"] = a.song_stop
        scs = {"id": f"{a.id}-{slug}", "title": f"{a.white} vs {a.black} -- cut to {slug} (private song)", "fen": fen_s,
               "orientation": "black" if flip_s else "white", "bpm": round(an["tempo"], 3), "seed": 9,
               "eval_start": {"cp": rows[0]["cp_before"], "label": rows[0]["eval_before"]}, "music_fit": mf,
               "song": {"file": a.song, "hit_requested": a.song_hit, "hit_beat_time": round(float(bts[hit]), 4),
                        "hit2_requested": a.song_hit2,
                        "hit2_beat_time": (round(float(bts[k0 + info_s["aux"]]), 4)
                                           if info_s.get("aux") is not None else None),
                        "window_start": mf["start"], "first_beat": round(float(bts[k0]), 4), "window_end": a.song_end, "hard_stop": a.song_stop,
                        "detected_tempo": round(an["tempo"], 3)},
               "build_info": info_s, "game": game_block(meta, moves, rows), "shots": shots_s}
        scripts.append((scs, a.song))
    for sc_, tp in scripts:
        if a.source:
            sc_["build_info"]["source"] = a.source
        p = ROOT / "scripts4" / f"{sc_['id']}.json"
        p.write_text(jsonfmt.dumps(sc_) if hasattr(jsonfmt, "dumps") else json.dumps(sc_, indent=1, ensure_ascii=False))
        bi = sc_["build_info"]
        beat = 60.0 / sc_["bpm"]
        st = bi["story"]
        print(f"wrote {p}\n  key ply {st['key']} {moves[st['key']]} ({rows[st['key']]['class']}), critical ply "
              f"{st['crit']} {moves[st['crit']]} ({rows[st['crit']]['class']}), run-up pops "
              f"{[moves[i] for i in st['early_pops']]}, morphs {bi.get('morphs')}\n  beats {bi['beats']} at "
              f"{sc_['bpm']:.1f} bpm -> drop {bi['beats']['drop'] * beat:.2f}s, mate {bi['beats']['mate'] * beat:.2f}s, "
              f"end {bi['beats']['end'] * beat:.2f}s (constant-tempo estimate)")
    if a.render:
        for sc_, tp in scripts:
            cmd = [sys.executable, str(ROOT / "tools" / "render4.py"), str(ROOT / "scripts4" / f"{sc_['id']}.json"),
                   "--workers", str(a.workers), "--no-sfx"]
            if tp:
                cmd += ["--music", tp, "--public-extras"]
            if a.draft:
                cmd += ["--draft"]
            print("+", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
