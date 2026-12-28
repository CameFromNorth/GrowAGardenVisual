# eight-in-a-row

Our own composed game (`edits/games/two-guns-composed.pgn`, 63 plies): a rook beats all eight men of the seventh rank in a windmill and refuses mate in one twelve
times. Chess first: photo pieces on a night board, one colour (electric blue) that belongs to the rook from the first picture to the last. Montagem Signal, beats 88 to
161 (57.438 s on), one constant gain of -5.55 dB, 47.6 s.

    table.py     every ply with its beat, checks, replies, mates in one -> moves.json
    plan.py      beat grid, words, tags, drawn strips
    draw.py      two linear planes: L the grey photograph, E the blue light; type, pieces, the contour of light
    board.py     the board from White's side, moves, trails, lines of check, ghost, crosses
    shots.py     the three 3D photographs (hook, the row of eight, the end); photo.py renders them with Mitsuba, white and blue lamps apart
    render.py    camera, guns, row of eight, "mate in one" tags, words, strips, transitions: --beats 88.6,120 | --range a,b
    film.py      print look; blue is light on the photograph and ink in the black-and-white stop
    sound.py     song and piece sounds;  "finals" writes edits/private and edits/out
    check.py     proves every claim of the film; "final" also checks the files

Build (pieces of 100 pictures through the shared lock): `edits/photo_set/setup.sh`, copy its meshes to `build/edits/eight-in-a-row/mesh` and the sprites of queen-for-king to
`.../sprites`, then `plates.sh`, `render.sh [from to]`, `sound.py finals`, `check.py final`.

Drawn pictures (6.7 % of the picture area): `build/edits/two-guns/clips/`: gun1, gun2, eyes, knight, bishop, lob, volley. Missing ones become a grey placeholder.
Font: Saira Condensed Black Italic, SIL OFL 1.1 (`fonts/OFL-Saira.txt`).
