# one-move-title

Ding Liren - Gukesh D, World Championship 2024, game 14 (Singapore, 12 December 2024): the last 15 plies, 51...Be6 to 58...Ke5, as a
24 s story in the look of `edits/queen-for-king` (flat board, black-and-white photo pieces, one red), in a dark room.
Song: After Dark, one uncut stretch from 185.149 s, one constant gain, 140 bpm. The band stops at 193.7 s and comes back at 195.465 s = 55.Rf2.

Two cuts from the same code:

    short   24.0 s   51...Be6 to 58...Ke5                                          edits/private/one-move-title.mp4        edits/out/one-move-title_sfx.mp4, _silent.mp4
    long    43.7 s   46.fxg4 to 58...Ke5, more story, two lines "not played"       edits/private/one-move-title-long.mp4   edits/out/one-move-title-long_sfx.mp4, _silent.mp4

The long cut is chosen with CUT=long in front of every command (plan_long.py replaces names of plan.py); its song stretch is 208.292-251.992 s: it ends with the song itself.
The last section runs in 16-beat phrases to 250.32 s, then the last chord dies away in the recording; 55.Rf2 is on the first beat of one of these phrases (229.751 s, 48 beats before the end).

Beat sync: check.py measures the onsets of the song and lists every landing against the nearest one. In the long cut every landing is on a strong (even) beat, every cut
and change of words on a whole beat. The short cut is older than this rule: its 54...Ke5 lands on the first beat after the band has stopped, where nothing is heard.

    plan.py      the film as data: song grid, landings (one ply every two beats), lines, red squares, camera
    shots.py     two 3D inserts without a board: the two kings (6.5 - 6.5) and the fallen white king; photo.py renders them with Mitsuba
    board.py, draw.py, film.py      flat board (White at the bottom), type, film look; from edits/fischer-13
    render.py    --beats=-24,0.05,.. | --draft | full, --workers N
    sound.py     song + piece and air sounds; "finals" writes edits/private and edits/out
    check.py     moves = PGN, claims (Stockfish), captions; "final" also the finished files
    build.sh     everything in order, "build.sh" or "CUT=long build.sh"; needs the sprites of edits/queen-for-king, the light meshes of edits/money-carlsen and edits/photo_set/setup.sh

Claims
- "game 14 of 14", "6.5 – 6.5", 2024: 14 classical games, Gukesh won the last one and the match 7.5-6.5, so it stood 6.5-6.5 before it. PGN header (round 14, 0-1, 2024.12.12);
  chess.com report https://www.chess.com/news/view/fide-world-chess-championship-2024-game-14 ; ESPN https://www.espn.ph/chess/story/_/id/42921797/
- "the champion": Ding held the title since 2023 (same reports).
- "white was a pawn down. / still a dead draw.": K R B P against k r b p p; Stockfish 17, depth 30, before 55.Rf2: about -0.1. Commentary found in the web search calls
  the ending drawn too, but which page said it could not be checked; the engine is the evidence.
- "only had to hold": a draw would have led to rapid tiebreaks (https://www.newsonair.gov.in/fide-world-chess-championship-gukesh-liren-tie-after-13th-game, also 6.5-6.5 after game 13), not to the title at once.
- "55.Rf2??": from about -0.1 to about -6 or worse (depth 30; -5.8 to -8.2 in two runs); the pawn endgame afterwards is lost, Stockfish shows mate in some runs.
- "his bishop had no escape": after 56...Bd5 every bishop move (57.Bb7, 57.Bc6, 57.Bxd5) can be recaptured, and on a8 it hangs. check.py verifies it.
- "white resigned": after 58...Ke5 (end of the PGN, 0-1). The falling king is a picture for it.
- "gukesh was 18. / the youngest undisputed world champion ever.": born 29 May 2006. "Undisputed" matters: Ruslan Ponomariov won the FIDE title in 2002, when the
  title was split, at a slightly younger 18 (https://en.wikipedia.org/wiki/Ruslan_Ponomariov, https://en.wikipedia.org/wiki/Gukesh_Dommaraju).
The web pages were read only as search results; the sites themselves could not be opened from the build machine.

Only in the long cut
- "a pawn down since move 29": 29.b4 Qxb4; White is one pawn down before every White move from then on, apart from half-finished trades (check.py).
- "still a dead draw": Stockfish 17, depth 20, before every White move from 30 to 55: between -0.20 and -0.08.
- "two wins each. nine draws.": Ding won games 1 and 12, Gukesh 3 and 11, games 2, 4-10 and 13 were drawn (https://www.365chess.com/tournaments/FIDE_World_Championship_2024_2024/46715).
- "a draw meant rapid tiebreaks": the newsonair page above.
- "55.Ra4 holds. the rooks stay on." (not played, with 55...Kf6 56.Bg2): Stockfish 17, depth 30: about -0.1 after each of the three moves.
- "if he plays on, the f-pawn runs. trade a pawn, the other queens." (not played, 59.Kd3 f4 60.gxf4+ Kxf4): Stockfish shows forced mate after 60.gxf4+; the engine's line queens the g-pawn.

In the short cut every move on the board was played. In the long cut the two variations are on a darker board under "not played".
Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
