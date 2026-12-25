# fischer-13

Donald Byrne - Bobby Fischer, Rosenwald Memorial, New York, 17 October 1956: the sequel of `edits/queen-for-king`, same black-and-white photo pieces, same type, one red.
Moves 5 to 23, then the king hunt 37 to 41...Rc2 mate, one move per beat. Song: Little Dark Age, one uncut stretch, one constant gain, 41.5 s.

    plan.py      the film as data: SONGS (song grid), LANDINGS (which plies, on which step), the story lines, ROOM (white / black), EVENTS (camera), PUNCH and SHAKE
    shots.py     3D pictures with their own clock: Hook (the boy and the queen), Mate (41...Rc2 on a real board), End (the boy and the fallen king), HookB (other opening)
    photo.py     renders them with Mitsuba (environment of edits/photo_set); real motion blur where something falls or flies, the rest by optical flow
    board.py, draw.py, film.py      flat board, type and film look, from edits/queen-for-king
    render.py    scenes, words, camera, the light that goes out: --beats 71,103.. (steps) | --draft | --range f0,f1 | --alt = other opening
    sound.py     song + piece and air sounds; "finals" writes edits/private and edits/out
    check.py     moves, claims, reading times, margins, landing pieces inside the picture; "final" also checks the finished files
    build.sh     everything in order; needs the meshes and sprites of edits/queen-for-king and the light meshes of edits/money-carlsen

Another song: add an entry to SONGS (file, seconds per beat, second of the strongest entry, step -> beat) and call everything with SONG=name; the 3D pictures are reused.
SONG=pg is the audition with The Perfect Girl (39.5 s, all moves from move 1). Another game: PGN, LANDINGS, the lines and EVENTS; the Mate shot is built for this mate.

Song: starts at 204.075 s; break from 218.9 s, full band at 224.417 s = 18.Bxb6; 0.61551 s a beat (97.48 bpm). Three beats before, 17...Be6: all lights go out except the one on b6.
Every check of Black falls on a beat, flips the room and lights the king's square. Red: "his queen", b6, the newest "check.", the checked king, "mate." and the crosses.

Claims
- Fischer, born 9 March 1943, was 13; Donald Byrne, born 12 June 1930, was 26 on 17 October 1956: twice his age in full years.
  Byrne's date: https://en.wikipedia.org/wiki/Donald_Byrne and https://worldchesshof.org/inductee/donald-byrne/
- 18.Bxb6 took the queen; 18...Bxc4+, 20...Nxd4+, 23...axb6 and 25...Nxd1 took two bishops, a pawn and a rook.
- Five checks in a row: 18...Bxc4+, 19...Ne2+, 20...Nxd4+, 21...Ne2+, 22...Nc3+.
- "13 moves later": from 23...axb6 to the position after 36...Ng3+.
- "the game of the century": Hans Kmoch's title in Chess Review, December 1956, page 374, as reproduced by Edward Winter
  (https://www.chesshistory.com/winter/extra/byrnefischer.html); ChessBase names the same source.

Two openings, the rest is identical, both start at 204.075 s of the song (3:24):

    a   edits/private/fischer-13.mp4              "he was 13. he gave away his queen."
    b   edits/private/short/fischer-13-b.mp4      "why would a 13-year-old give up his queen?"

Without the song: edits/out/fischer-13_sfx.mp4, _silent.mp4, fischer-13-b_sfx.mp4, -b_silent.mp4.

Other songs, same story and picture, opening a (YouTube blocked the Little Dark Age film; these two songs run without a block in queen-for-king and puppet-king):

    SONG=sr   Stress Relief (sped up)     edits/private/fischer-13-sr.mp4   40.8 s   song from 141.41 s   18.Bxb6 at 160.09 s, mate at 177.2 s
    SONG=dc   Discord (Eurobeat remix)    planned as edits/private/fischer-13-dc.mp4, not rendered yet; 41.7 s, song from 45.83 s, 18.Bxb6 at 64.15 s, mate at 82.4 s

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.
