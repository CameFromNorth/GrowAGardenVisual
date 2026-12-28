# fischer-byrne-1963

Robert Byrne - Bobby Fischer, U.S. Championship, New York, 18 December 1963, 0-1: 12...e5 to 21...Qd7, White resigns, then the line that was not played, to mate.
Song: Stress Relief (sped up), starts at second 144.519 (2:24.5), one uncut stretch, one constant gain, 34.7 s. Family of `edits/fischer-13`, other room: black, a door ajar, two onlookers next door.

    plan.py      the film as data; the ruler is beats of the song from the entry at 160.085 s: landings, scenes, story lines, room, camera, dives
    shots.py     3D pictures: Hook (white king by the door), Next (the two next door), Mate (25...Qg2 on a real board)
    photo.py     renders them (environment of edits/photo_set); --size 540x960 --out build/.../low/<shot> for the draft
    render.py    scenes, words, camera, light: --beats=-39,0.1 | --draft --plates low | --range f0,f1
    sound.py     draft | finals          check.py  moves, claims, times, margins; "final" also checks the finished files

"he" is always Fischer, his opponent is "white". Built on viewer data of queen-for-king: no quiet opening (six plies before the sacrifice), something new at least every 2 s
between 3 and 11 s, two seconds after the mate; the last frame falls into the white king who stands in the first picture.

Claims
- Score: identical in two lichess studies (80A9TQeT and WSdWU9JC), PGN in edits/games/rbyrne-fischer-1963.pgn.
- "the experts said fischer was losing", "next door they still thought he was losing": Robert Byrne wrote that at the very moment he resigned both grandmasters who commented
  for the spectators in a separate room believed he had a won game (quoted in https://en.wikipedia.org/wiki/Robert_Byrne_(chess_player)). A second search gives the same account and a game note that they told
  their audience so. Both were read as search excerpts only, not on the pages themselves.
  "they told everyone": a commenting grandmaster told the audience Byrne had a won game (lichess study WSdWU9JC).
- "he gave away a knight": 15...Nxf2 16.Kxf2, a knight for a pawn. The second knight (18...Nxg2) took a bishop: a trade. After 21...Qd7 White is a whole piece ahead.
- Not played: 22.Qf2 Qh3+ 23.Kg1 Re1+ 24.Rxe1 Bxd4 is the line Fischer said he had hoped for; 25.Qxd4 Qg2 mate is the natural capture. Stockfish: Black wins after every 22nd move,
  and White can avoid the mate only by losing the queen (25.Re4 Bxf2+).

Files: edits/private/fischer-byrne-1963.mp4; without the song edits/out/fischer-byrne-1963_sfx.mp4 and _silent.mp4.  Dark pictures: only the lights-out at 21...Qd7 (1.4 s).

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
