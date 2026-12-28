# gold-coins

Levitsky - Marshall, Breslau 1912, every ply from 7.O-O to 23...Qg3 0-1, as a 44.4 s black-and-white film with very large type: a sister of `edits/queen-for-king` (code from `edits/eight-years`, same
sprites and film look).
Song: Can You Feel My Heart (sped up), one uncut stretch, 55.699 to 100.066 s, one constant gain. Pulse 0.755 s: bass drum on even beats, snare on odd ones (measured table in `plan.py`), one ply per beat.
23...Qg3 lies on beat 44 (88.956 s): the bass drum adds more energy there than on any other beat of the stretch (`beats.py`: 0.93, the next one 0.70).
Ending: not the real end of the song (used by `edits/queen-f7-1959`), but the end of the chorus before the quiet middle part: the band lands together at 98.017 s and stops, its chord rings on, and the film
ends 2.05 s later, just before the next note (about 100.15 s). Other films used 129.7-159.7 s (`glass-heart`) and 149.2-180.1 s (`queen-f7-1959`): no overlap.

    plan.py      beat table, landings, when each picture is on, the game from the PGN
    beats.py     finds the pulse, measures the drum on every beat, the energy of every blow, the level; "beats.py" prints the table
    shots.py     the three pictures: Hook (his queen and the three that can take her), Father (a black king on the winners' steps), Last (the white king falls before her, then coins)
    photo.py     renders them with Mitsuba at 720x1280 (every frame while coins fall, else every 2nd to 6th; the rest is optical flow); also turns the coin; plates.sh runs it
    draw.py, board.py, film.py, chalk.py      type and sprites, flat board from Black's side, film look, chalk marks
    render.py    SCRIPT (all words), camera events, dives, scenes: --beats 0,7.6,.. | --draft | full, --workers N
    full.sh      the full render in parts that survive a restart
    sound.py     song + piece, chalk, coin and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, landings against the drums, claims (Stockfish), mate table, captions, still time of the two final positions; "final" also the finished files
    build.sh     everything in order

Moves: `edits/games/levitsky-marshall-1912.pgn`, copied from https://en.wikipedia.org/wiki/Levitsky_versus_Marshall (page opened). Moves 14-20 agree with the score on
https://m.gameknot.com/annotation.pl/dsb-kongress-xviii-1912-sicilian-defense-marshall-gambit-b23-0-1?gm=17546 and 21-23 with other pages (search summaries only). The final position equals the diagram on
the Wikipedia page. No copy was found on lichess.

Facts (opened: the English Wikipedia; everything else only as search summaries)
- "marshall offered his queen to 3 enemies.": pawns on f2 and h2 and the queen on g5 can take on g3. Nobody took her: White resigned. So "offered", not "gave" or "sacrificed".
- "he was champion of america for 27 years.": 1909 to 1936, https://en.wikipedia.org/wiki/Frank_Marshall_(chess_player) , https://worldchesshof.org/?p=1800 .
- "he played for the world title. he did not win one game.": against Lasker, 26 January to 8 April 1907, eight losses, seven draws, no win; the same Wikipedia page, https://www.olimpbase.org/ind-wcc/wc1907-wch.html .
- "five years later: breslau, 1912. he had black.": 20 July 1912.
- "as the story goes, they threw gold on his board.": a legend, and marked as one. Marshall told it himself ("the spectators ... threw gold pieces on my board"); his wife "disclaims even a shower of pennies"
  (Horowitz, quoted by Wikipedia); Edward Winter: not in the notes printed in 1912, https://chesshistory.com/winter/extra/marshall1.html .

Chess (check.py)
- "his queen stepped out." 12...Qd6, her first move; "she came closer." 16...Qc5; "she took a pawn." 18...Qxc3; "white's queen came too." 20.Qh5; "he took a bishop." 22...Rxh3 (material was even before it).
- "three could take her. none would help.": Stockfish, all 41 legal moves lose; the best is 24.Qxg3, about -5.
- "if a pawn takes her: mate.", marked "not played": 24.hxg3 Ne2# is shown; 24.fxg3 Ne2+ 25.Kh1 Rxf1# is mate too.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.

Note (supervisor): the delivered edits/private/gold-coins.mp4 had its audio lowered by one constant 4.6 dB after the build (from -7.7 to -12.4 LUFS, video stream copied), to match the other films. sound.py still produces the louder mix.
