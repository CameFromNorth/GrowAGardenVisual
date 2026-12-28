# Stil 5 — "clock duel" (Stil 4 board + live player clocks + match scoreboard)

For a real blitz game where the clocks and the match story matter more than a mate. Board, pieces, badges, glows and
colours are engine4's, unchanged; everything new lives in `engine5/`. 1080×1920, 30 fps, English.

```
engine5/duel.py       player bars (name, rating, last move + badge, real clock), scoreboard, saucer + beam, pops, layouts
engine5/audio5.py     the song from its first sample at one constant gain, move sounds >= 14 LU behind it
engine5/validate5.py  moves, final position, clocks against the PGN %clk, beat grid, caption claims (runs before a render)
scripts5/build_game10.py   PGN + engine table -> scripts5/wittyalien-hikaru-game10.json (all timings live here)
tools/render5.py      --frames t,t,.. | --draft | full render (private song cut, _silent, _sfx) | --remux-audio
```

## Rules
* **Clocks are data.** After every landing the bar shows the PGN value; in between, the side to move runs down evenly to its
  next value. Side to move: lit panel. < 30 s amber, < 10 s red with tenths, pulse on the beat. After the last move both stay bright.
* **Beat grid** (Queen St sped up): beat = 0.51543 s, first hit 0.028 s, loop = 16 beats. One ply per beat from beat 6;
  half-beat plies only from move 45 on (at most 10). Big moments sit on loop starts: 6.Nxf7 = beat 16, 44.Rxd3 = 96, draw = 112, end = 128.
* **Layouts** `play` (board 832 px, bars 122 px, captions y ≈ 288) and `race` (board 896 px, bars 180 px, clocks 132 px,
  no eval bar, no captions). `cam_for(layout)` gives the board camera that fits the bars.
* **Honest verdicts.** Badges come from `engine4/classify.py` (depth 20). One exception, on purpose: 6.Nxf7 is a named book
  line; the edit shows the engine's class for its loss (0.17 → MISTAKE) instead of BOOK. Peak claims were re-checked at
  depth 30: 41...Kg4 lets White win (+0.4 → +2.9), 44.Re3+ keeps +4.4, 44.Rxd3 is 0.0.
* Nothing gives a key move away; captions never sit on pieces in play, clocks or each other. "DRAW" uses the empty lower half of the board.
* The last frame is the hook's first frame (0–0, empty boxes) and the cut ends on a loop boundary: picture and song loop cleanly.
* No chess.com logos, avatars or copied UI; saucer, beam, bars and scoreboard are drawn in code.

Song renders go to `out5/private/` (git-ignored); `_silent` and `_sfx` to `out5/`.
