# pride-and-sorrow

Paul Morphy, who quit chess at 22, told over Louis Paulsen - Paul Morphy, New York 1857 (every move from 8...b5 to the end, 28...Be3). A sister of `edits/queen-for-king`:
same black-and-white film look, type, photo pieces and dives. 44.4 s. Song: Space Song (sped up), 51.118-95.485 s (to the end of the first chorus), one constant gain.

    plan.py      measured beats, landings, when each picture is on, the game from the PGN       beats.py   measures the beats
    shots.py     the three new 3D pictures (king lying down, king at a law office door, king on law books) and the mirrored queen of queen-for-king
    photo.py     renders them with Mitsuba (environment of edits/photo_set), every 3rd, 4th or (door) 6th frame; the rest is optical flow, for the door exact plane geometry
    board.py draw.py film.py   as in queen-for-king          render.py   captions (CAPS), camera events, dives, scenes: --beats 0,12.6 | --draft | full
    sound.py     song + piece and air sounds; "finals" writes edits/private and edits/out        check.py   checks ("final": the files too)
    build.sh     everything in order

A step in the code is half a beat (0.37 s). Moves land on beats only, one beat (0.739 s) apart; 17...Qxf3 is on the first note of the first chorus, after one empty beat.
The song has no real ending (it fades for about 25 s), so the film ends with the last bar of the first chorus, where the drums stop; that chord leads back into the first one.
Type stands still on the screen, at least 60 px from the edges, and no two letters touch (`pair_gap` in draw.py). check.py fails if a caption stands still for less than 1.5 s (2 s for three
lines), if a square of a move is outside the picture when it lands, if a dive burns out, or if the closing text is over 10 words or 5 s.

## Facts
Wikipedia, chess.com, Wikisource, American Heritage and chesshistory.com cannot be opened from here: search summaries of 26 Dec 2026 only.

- "quit at 22", 1859: born 22 June 1837, so 22 from June 1859. "Returning to New Orleans in late 1859 at the age of 22, he retired from active chess competition to begin his law career";
  a chess.com blog and the USCF Sales biography also say 22; December 1859 "he had given up serious chess". One lichess blog says 21. He still played private and odds games after that.
- "the best in the world": beat Löwenthal, Harrwitz and Anderssen in 1858 (Wikipedia, Gutenberg 34180); Chessmetrics ranks him first from 1858 to early 1862. There was no official title then.
- "he was 20": from the birth date and the game's date (November 1857; sources give the 3rd or the 8th).
- "he wanted to be a lawyer. too young. so he played.": law degree on 7 April 1857; Louisiana admitted lawyers from 21, so he could not work yet and accepted the invitation to the congress (Wikipedia; chess.com blogs and forum; at first he declined, an uncle persuaded him).
- The game: sixth of the final match of the First American Chess Congress (lichess studies, chess.com blog).
- "he became a lawyer. people saw a chess player.": admitted to the bar, but rarely practised; three tries at a law office (64 Parishes, Wikipedia summaries); "people went to him out of curiosity and not as an attorney" (chess.com club article);
  American Heritage: the public could not believe a world chess champion would care for their legal problems; chess.com profile: would-be clients wanted to discuss chess. Later writers, not records of the time.

## Chess (all checked in check.py)
- PGN: lichess study XNplF9gb/bH2PAcl3, same moves as study m2cqR2AB/SMfHi7Ts.
- "his queen for a bishop": 17...Qxf3 takes the bishop, 18.gxf3 the queen. "white paid with his queen": 25...Bxf1 takes the queen, 26.Rxf1 the bishop. The pawns f3 and f2 fell in between.
- "white wanted to trade queens": 17.Qa6 attacks the queen on d3. "lost his wall": 18.gxf3 opens the g-file.
- "the king had to run. back and forth. no way out.": h1 g1 f1 g1 h1, every one of these moves answers a check; Stockfish sees a forced mate after 22.Kf1 and 23.Kg1. "mate was next": 24...Bxf2 threatens Bg2 mate (25.Qf1 stops it).
- "white attacked on the other side": 13.b4, 14.a4, 15.Qxa4, 16.Ra2. Morphy missed quicker mates on moves 22-24.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
