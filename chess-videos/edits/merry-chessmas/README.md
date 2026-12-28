# merry-chessmas

Reinisch - Traxler, Hostoun 1890 (all 34 plies) as a Christmas film. "White got a queen for christmas": the queen is the present, 9.Nxd8 opens it on
the bass (beat 21), the world turns from a cold night to Christmas, the white king is hunted along a string of lights and mated by a pawn (beat 40).
Song: music_in/reel-audio-46729.mp3, whole, one constant gain. 24.0 s, 720 frames, the end fades into the first frame.

    plan.py      beat grid, landings, words, camera, the king's way, crosses
    bake.py      Mitsuba (environment of edits/photo_set): pieces in cold and warm light, Santa hats with real fur strands, boards, present, star, bulbs, firs
    scene.py     skies and forests in layers, snow-capped title letters, flying sides of the box
    render.py    skia layers, camera, sub-frame motion blur, glow and grain: --beats 5,16 | --draft | full
    sound.py     song + piece, paper and small bell sounds; "finals" writes edits/private and edits/out
    check.py     moves, mate, beats, flight squares, king and checking piece in the picture; "final" also the finished files
    build.sh     everything in order

9.Nxd8 is the losing capture (Stockfish: 9.a4 about -9, after 9.Nxd8 Nc5+ mate in 8). Seen from Black's side.

Font: Lilita One (Juan Montoreano), SIL OFL 1.1, `fonts/OFL-LilitaOne.txt`. Everything else was made for this film.
