# two-fools

Schulder - Boden (all 30 plies, seen from Black's side) as a midnight circus on a chessboard. In French the bishop is "le fou", the fool: Black
gives away his queen and his two bishops mate the king from two sides. Song: Fools on Parade, whole and unchanged. 15.9 s, the picture loops.

    plan.py      beat grid, landings, words, whips, the game from the PGN
    photo.py     Mitsuba (environment of edits/photo_set): board sprites under one lamp, the black bishops with a red ruff, the picture of the two bishops
    draw.py      numba kernels, type (League Gothic, slightly worn), piece sprites, shadows that fall away from the lamp
    board.py     board, moves, taken pieces, red lines, crosses, the lamp's light on the board
    tent.py      canvas stripes (one step per bar), cone of light, dust
    film.py      tone curve, halation, warm red, grain, gate weave
    render.py    camera (KEYS), light, words, whips: --at 0.5,4,.. | --draft | full, --workers N, --range a,b
    sound.py     song at one constant gain + quiet wood, two deep hits, lamp click; "finals" writes edits/private and edits/out
    check.py     moves, mate, only legal reply, squares held by the two bishops, beat grid; "final" also checks the finished files
    build.sh     everything in order

Beats: k at 0.042 + k x 0.3335 s, three to a bar. Plies 1-27 land on beats 6-32, one per beat; dark from 33; 14...Qxc3+ on 36 (12.05 s), 15.bxc3 on 39,
15...Ba3 mate on 42 (14.05 s).

Year and place are left out on screen: London 1853 is only the usual attribution (Edward Winter, chesshistory.com/winter/extra/boden.html, notes that the
early printings give neither), so the film says "boden's mate".

Font: League Gothic (The League Gothic Project Authors), SIL OFL 1.1, `fonts/OFL-LeagueGothic.txt`.
