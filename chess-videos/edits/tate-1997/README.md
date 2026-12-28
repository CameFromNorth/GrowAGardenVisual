# tate-1997

Emory Tate - Leonid Yudasin, U.S. Masters, Oak Brook (Illinois), March 1997, 1-0. Sibling of `edits/queen-for-king` (black-and-white photo pieces, very large type,
one red) with its own light: night, one hard lamp that hangs over the board and swings with the song (to and fro in 8 beats), so every shadow swings. The lamp leans to the last
move, closes to one spot for under half a second before 19.Nf5, 24.f6 and 38.Qg8+, and leans to the black king once both white knights are gone.
Song: Space Song (sped up), one uncut stretch 207.124-248.524 s, one constant gain, 41.4 s; the last picture has the knight, the camera and the lamp where the first has them.

    plan.py      beat grid, landings, cuts, the game from the PGN plus the line that was not played; writes game.json for the 3D board
    shots.py     3D pictures: Hook, HookB (other opening), Fall (the king), Mate, End; photo.py renders them (Mitsuba, needs PHOTO_THREADS >= 2)
    board.py     flat board: lamp light, long shadows, moves          draw.py, film.py   type, pieces, film look (from edits/queen-for-king)
    render.py    type (CAPS), camera (EVENTS), lamp (FOCUS), scenes: --beats 2,18.5 | --draft | --range f0,f1 | --alt | --plates half
    sound.py     song + piece and air sounds; "draft", "finals"        check.py   moves, claims, light, reading times; "draft", "final"
    build.sh     everything in order; needs the meshes and sprites of edits/queen-for-king and the light meshes of edits/money-carlsen

Song, measured: beat 0.3697 s (162.3 bpm); 207.154 s loud chord (first frame); 213.07 s the full band enters, +3.5 dB within one beat (19.Nf5); 218.99 s bright chord (24.f6);
235.25 s heaviest bar (the king falls); 242.64 s chord (mate); 248.55 s the chord of the first frame again.

Score: identical in the Lichess masters database (hSIZdAlm) and in Caissabase; parts quoted by The Spectator, ChessBase, The Chess Drum and The Washington Times agree. Last move: databases
have 36.Qh6; The Chess Drum ("according to bystanders and Tate himself, the move was 36.Qg5!") and The Spectator ("36 Qg5 Black resigns") have 36.Qg5, used here.
Date: March 1997 (analysed in Chess Life, July 1997); the text of one Washington Times article says 1996, its game header March 1997.

Claims (these web pages were read as search extracts only, the sites are not reachable from the build machine)
- "he was never a grandmaster": International Master, title 2007 (https://en.wikipedia.org/wiki/Emory_Tate)
- "they feared him anyway" / "so feared": "one of the most feared tacticians on the American tournament circuit" (same page), "one of the most feared players in the U.S."
  (https://www.bayareachess.com/enrich/staff/emory/), "feared" also in https://en.chessbase.com/post/rest-in-power-emory-tate-1958-2015. No grandmaster is quoted, so the film does not say so.
- "1997. a grandmaster sat down.": Yudasin was a grandmaster, rated 2600 in the database.
- "now the king stood in the open": after 28.gxf7+ only the h-pawn is left of the black king's pawns.
- "he gave away a knight. then the other.": 19.Nf5 exf5 and 24.f6 Nxd5; after that White has no knight. "then he took the queen": 32.Rxd8.
- "the grandmaster resigned": after 36.Qg5. "not played": 36...Ng4 37.Qxg4 Ra8 38.Qg8+ Rxg8 39.fxg8=Q mate; no defence lasts longer (Stockfish: mate in 3).
- "they call it his immortal game": two pages have the title "Emory Tate's Immortal Game": the article and video of Daily Chess Musings
  (https://dailychessmusings.com/2020/07/12/emory-tates-immortal-game/) and a thread in the Chess.com forum (https://www.chess.com/forum/view/general/emory-tates-immortal-game).

Two openings, the rest is identical, both start at 207.124 s of the song:
    a   edits/private/tate-1997.mp4             "he was never a grandmaster. they feared him anyway."
    b   edits/private/short/tate-1997-b.mp4     "why was he so feared? he was never a grandmaster."

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
