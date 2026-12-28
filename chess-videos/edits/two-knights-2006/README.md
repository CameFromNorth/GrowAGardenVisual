# two-knights-2006

Karjakin - Anand, Corus, Wijk aan Zee, 14 January 2006 (round 1): every ply from 23.Qc3 to 37...Qc4+ 0-1, as a 45.8 s black-and-white film with very large type: sister of `edits/queen-for-king` and
`edits/eight-years` (same code, sprites, film look).
Song: I Will Survive, one uncut stretch, 190.683 to 236.450 s, one constant gain. No earlier film used it (last-pawn 18.475-68.74, bishop-g7-1983 119.774-150.274).
122 beats a minute, bass drum on every beat: one beat is 0.492 s (faster than the 0.5 s limit), so every ply lands on every second beat, the snare, 0.984 s apart.
From 214.8 s on the snare is about twice as strong: 31...Rxf8, 32.Qxf8 and the hunt of the king lie there. 24...Nc7 is the strongest landing before that.
Ending: the song's own end, which is a fade in the recording (from about 229 s). The film ends inside it at 236.45 s, about 19 dB below the band; nothing is added but 50 ms at the last sample.

    plan.py      beats, landings, when each picture is on, the game from the PGN
    beats.py     measures the onsets next to every beat and the level per second
    shots.py     the pictures: Hook (a black knight goes over in front of the white queen), Mother (black queen and small pawn at a chess table), Last (black queen and rook, the white king has fallen)
    photo.py     renders them with Mitsuba at 720x1280 (every 6th or 8th frame, more while the knight falls; the rest is optical flow)
    draw.py, board.py, film.py, chalk.py      type and sprites, flat board from Black's side and the mate on the blackboard, film look, chalk marks
    render.py    SCRIPT (all words), giants, camera events, dives, scenes: --beats 0,7.6,.. | --draft | full, --workers N
    full.sh      the full render in parts that survive a restart
    sound.py     song + piece, chalk and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, landings against onsets, claims (Stockfish), table of the mate, captions, still pictures; "final" also the finished files
    build.sh     everything in order

Moves: `edits/games/karjakin-anand-2006.pgn` from https://explorer.lichess.ovh/masters/pgn/fRY2MSme . The same 74 plies, 0-1, stand in https://en.wikipedia.org/wiki/Viswanathan_Anand (opened, compared by check.py).

Facts (opened: Wikipedia, lichess; www.chess.com, chessgames.com, chessbase.com, bcmchess.co.uk and nytimes.com refused the build machine: search summaries only)
- "his mother taught him at six.": Wikipedia ("learned to play chess at the age of six from his mother"); summaries of https://ebsco.com/research-starters/biography/viswanathan-anand and others.
- "he played so fast they called him “lightning kid.”": Wikipedia ("Known for his rapid playing speed as a child, Anand earned the sobriquet"); summaries of
  https://theprint.in/pageturner/excerpt/how-vishwananthan-anand-joined-sachin-tendulkar-leander-paes-as-a-superstar-in-the-1980s/1091074 and https://thebridge.in/vishwanathan-anand-the-tiger-cub-from-madras/ .
- The two pieces: Wikipedia, on this game: Anand came "to sacrifice both a bishop and knight, before beginning a checkmate attack with just his rook and queen" (its source: R. Byrne, New York Times, 19 February 2006).

Chess (check.py)
- "anand gave his knight for nothing.": 24...Nc7 takes nothing, gives no check, the knight is not defended; 25.Qxc7 took it and Black took no piece or pawn before the bishop fell too (26.Qxe7).
  "for nothing" is the material price: Stockfish has Black clearly better after it (-1.9).
- "he offered his knight. / then his bishop. / then his rook.": 25.Qxc7, 26.Qxe7, 31...Rxf8 32.Qxf8 (the rook took a knight that had been a pawn one move before). A third exchange, knight for knight on a3, is even.
- "white attacked his king.": 27.g6, 28.fxg6, 30.gxf7+. "he broke into the king's house.": 28...Nxa3+ 29.bxa3 Rxa3. "white made a new knight.": 31.f8=N+.
- "he had a queen and a rook left.": the position after 32.Qxf8 (and pawns). "the white king had to run.": b1-b2-c3-d3-d4-c3, every step out of a check.
- "white resigned.": the score ends 0-1 after 37...Qc4+, White to move, in check, not mate.
- "if the king moves: mate.", marked "not played": there are two legal moves. 38.Kb2 Qc2# is shown; 38.Kd2 Ra2+ 39.Ke1 Qe2# is the other one.
- "he gave three pieces for one king.": knight, bishop, rook, as above.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
