# spassky-applauds

Bobby Fischer - Boris Spassky, World Championship 1972, game 6 (Reykjavik, 23 July 1972): 27.Rxf5 to 41.Qf4 and Black's resignation, as a 41.9 s story
in the look of `edits/one-move-title` (flat board, black-and-white photo pieces, one red, dark room).
Song: Stress Relief (sped up), one uncut stretch from 141.411 s to the real end of the song (the file ends at 183.136 s), one constant gain, no fade, 154.5 bpm.
The owner wants the song to finish in the film: "so did spassky." lands as the band stops, the last chord rings out under it, 0.2 s of silence is left.
A stretch that ends at the song's end necessarily overlaps the ones used before (141.41-182.2 and 144.52-179.3).
Film beat b = beat b + 152 of the song. 38.Rxf6 opens a 16-bar section (166.3 s). The drums rest on film beats 248-251 and 256-259; no move is played there, Black waits too.

    plan.py      the film as data: song grid, landings (every move on a measured kick, two beats = 0.78 s apart or more), the line not played, words, red squares, camera
    shots.py     two 3D inserts without a board: the two kings (2.5 - 2.5) and the two kings again, the black one bows; photo.py renders them with Mitsuba
    board.py, draw.py, film.py      flat board (White at the bottom), type, film look
    render.py    --beats=212,276,.. | --draft | full, --workers N
    sound.py     song + piece and air sounds; "finals" writes edits/private and edits/out
    check.py     moves = PGN, claims (Stockfish), captions, every landing against the measured kicks (limit 33 ms); "final" also the finished files
    build.sh     everything in order; needs the sprites of edits/queen-for-king, the light meshes of edits/money-carlsen and edits/photo_set/setup.sh

PGN: `edits/games/fischer-spassky-1972-g6.pgn`, all 81 plies identical to the lichess masters database, game rWrwdkZw (https://explorer.lichess.ovh/masters/pgn/rWrwdkZw).

## Claims
Web pages could only be read as search results (chessbase, chess.com and wikipedia are blocked on the build machine).
- "the world champion applauded the man who beat him." / "the crowd applauded. so did spassky.": after game 6 Spassky joined the audience in applauding Fischer's win.
  https://www.chess.com/blog/ThummimS/world-chess-championship-1972-game-6 , https://www.chess.com/article/view/50-year-anniversary-fischer-spassky-game-6 ,
  https://en.wikipedia.org/wiki/World_Chess_Championship_1972 . Two search summaries attached the applause (or Fischer's remark "that was class") to game 3 or 4;
  the pages about game 6 place the applause after game 6.
  The film does not say that he stood up: the wording of the sources differs. The bowing king is a picture, not a claim.
- "game six", "reykjavik, 1972": PGN header. "the match of the century": the usual name, https://www.chess.com/article/the-match-of-the-century
- "2.5 – 2.5": level after five games, https://en.chessbase.com/post/50-years-ago-today-fischer-spassky-game-six , https://books.chessbase.com/de/modern-classics/fischer-spassky-1972
- "fischer played the queen's gambit. his first in a serious game.": as White. ChessBase (page above): for the first time in his life he played the Queen's Gambit; chess.com
  (anniversary article): first time with White in a classical game, exhibitions excluded. He began with 1.c4, which he had played before (sources: a few times), so the film does not call 1.c4 new.
- "one knight guards his king", "the last guard" (his only minor piece), "has no cover" (one pawn left on the e- to h-files): check.py.
- "the pawn on e6 cut black in half": a picture for the protected passed pawn on e6 (a judgement, not a measurement).
- "every spassky move loses." / "so he can only wait." / "back and forth.": moves 32-36, Black's best move is still about +4 for White (Stockfish 17, depth 22). The queen really went e8, d8, e8, d8, e8.
- "38.Rxf6!": Stockfish's first choice, about +7; the runner-up is about +5.6.
- "if he waits again: not played / mate.": 41...Qd8 42.Rf8+ Qxf8 43.Qxf8+ Kh7 44.Bd3#. The longest defences in the final position last longer (41...Kg7, about +10).
- "spassky resigned.": after 41.Qf4. The falling king is a picture for it.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
