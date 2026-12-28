# money-carlsen

Carlsen - Karjakin, World Championship tiebreak, New York, 30 November 2016: the last nine plies before the end, 50.Qh6+, and the two mates that
were not played. Trend edit in black and white with one money green. Song: Money So Big from its first second, one constant gain, 25.7 s (770 frames);
the last frame is the first one in negative and sits on the same beat grid.

    plan.py      beat grid (808 on 0, 1.5, 3, 4.5, 6 of every 8 beats, drop on beat 19 = 8.587 s), landings, the game from the PGN
    lite.py      lighter copies of the shared piece meshes (60 000 faces)
    scene3d.py   3D pictures (Mitsuba, environment of edits/photo_set): A B C = 50.Qh6+ from three sides, M1 M2 = the mates, K = he tips his king, Z Q0 L = single pieces
    draw.py      type, piece sprites (from edits/queen-for-king), film.py: tone curve, grain, dust, black-white swap that leaves green alone
    render.py    the edit: flat board, camera, words, hits (HITS), chips, crack in h6; --stills 0,60 | --range a,b | --half
    sound.py     song + piece sounds; "draft" / "finals"
    check.py     rules, claims, landings against the bass; "final" also checks the finished files
    build.sh     everything in order

Colour: act one is only black and white, green arrives with the queen. White room = played, black room = not played (marked).
The crack that 50.Qh6+ leaves in h6 stays in the board until the end. Claims checked: mate in one (Qg2) threatened after 48...Qf2 and 49...Kh7; exactly two
legal replies to 50.Qh6+, both lose to mate at once; Karjakin resigned; Carlsen was born on 30 November 1990 and kept his title.

Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.

Words before the drop (the owner's): "yeah / they say magnus keep evolving / how you steady with it", each fully there on its onset in the voice (SUNG in plan.py);
TEXT_OFFSET in plan.py moves all of them. No words from 4.55 s to the drop.

Three openings, the rest is identical, the song is always one uncut stretch:

    a   edits/private/money-carlsen.mp4            song from 0.0 s, 25.67 s
    b   edits/private/short/money-carlsen-b.mp4    song from 4.8 s, 20.87 s: "magnus was one move from getting mated."
    c   edits/private/short/money-carlsen-c.mp4    song from 0.0 s, 25.67 s: the green impact first, "why?", then a
