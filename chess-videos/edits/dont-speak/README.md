# dont-speak

Rotlewi - Rubinstein, Lodz, 26 December 1907 ("Rubinstein's Immortal"): every ply from 15.O-O to 25...Rh3, White resigned, as a 43.7 s black-and-white film with very large type:
a sister of `edits/queen-for-king` and `edits/two-knights-2006` (same code, sprites, film look).

Song: Don't Speak (No Doubt), one uncut stretch, 114.031 to 157.698 s, one constant gain, not sped up. No earlier film used the song.
76 beats a minute, 0.789 s a beat. Every ply lands on a measured drum stroke. In the guitar solo the drummer leaves out the third beat of the bar: nothing lands there (gaps of two beats, once three).
The hardest stroke of the stretch (142.45 s) is 24.Qxd2, the rook falls; the second hardest 25...Rh3; the third 22...Rxc3, the queen is left to be taken.
Ending: the real end of the song is a 12 s fade (from about 246 s), so the film ends where the band stops: last stroke at 155.08 s, then only one bass note rings on,
7 dB down by the end. The singer enters again at 158.2 s; the film is over 0.5 s before that.

    plan.py      the measured beats, landings, when each picture is on, the game from the PGN
    beats.py     measures the onsets next to every beat, the level per second and how the stretch ends
    shots.py     the pictures: Hook (the black queen goes over, a rook stands behind her), Shy (a black king half hidden by a wall, a small chess table), Last (rook, knight, the fallen white king)
    photo.py     renders them with Mitsuba at 720x1280 (every 6th or 8th frame, more while the queen falls; the rest is optical flow)
    draw.py, board.py, film.py, chalk.py      type and sprites, flat board from Black's side and the mate on the blackboard, film look, chalk marks
    render.py    SCRIPT (all words), giants, camera events, dives, scenes: --beats 0,7.6,.. | --draft | full, --workers N
    full.sh      the full render in parts that survive a restart
    sound.py     song + piece, chalk and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, landings against onsets, claims (Stockfish), table of the mate, captions, still pictures; "final" also the finished files
    build.sh     everything in order

Moves: `edits/games/rotlewi-rubinstein-1907.pgn`, main line of https://lichess.org/study/fbCBweq9/xPghDYy1 . The same 50 plies and 0-1 stand in https://en.wikipedia.org/wiki/Rotlewi_versus_Rubinstein
(page source opened, compared by check.py). The study plays on to 27...Rxh2#; Wikipedia ends the game with 25...Rh3 and "White resigns": the film does the same.
www.chess.com, chessgames.com, chessbase.com could not be opened: search summaries only.

Facts
- "rubinstein gave his queen. then a rook.": Wikipedia, on this game: "a brilliant queen and rook sacrifice"; "despite being down in material by a queen and rook for two minor pieces".
- "he was a shy man.": search summaries of https://chess.com/blog/kahns/a-century-of-chess-akiba-rubinstein-1900-1909-2 ("painfully shy", from an English biography of 1939)
  and https://www.chess.com/blog/KoanPasha/lost-crowns-series-akiba-rubinstein ("quiet and shy"). Character only; nothing on his health.
  "he let the pieces talk." and "he was quiet. the board was not." are poetry on the same fact.
- "he learned chess late, as a teenager.": Wikipedia (opened): "at the relatively late age of 14"; other summaries say 16 (chess.com, thechesspedia.net) or 17 (encyclopedia.com). A teenager in all of them; the film gives no age.
- "he gave up his studies to play.": Wikipedia (opened): in 1903 he decided "to abandon his rabbinical studies and devote himself entirely to chess"; the same in summaries of chessbase.com and lichess.org.
- "lodz, 1907. he played black.": Wikipedia, PGN.

Chess (check.py)
- 22...Rxc3 takes a knight and leaves the attacked queen (she had eight moves); 23.gxh4 takes her. 23...Rd2 takes nothing; 24.Qxd2 takes the rook. 24...Bxe4+ takes a bishop. Given: queen and rook; taken: knight and bishop.
- "his bishops aimed at the white king.": after 20.Kh1 the bishop b7 stands on the diagonal of g2 and h1, the bishop b6 covers g1.
- "mate was coming.": in the final position Black mates in at most three moves whatever White plays; after 17 of the 20 legal moves at once.
- "if the queen takes: mate.", marked "not played": 26.Qxe4 Rxh2#. Checked by the rook h2; g1 is covered by the bishop b6, g2 by the rook, h2 by the knight g4.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
