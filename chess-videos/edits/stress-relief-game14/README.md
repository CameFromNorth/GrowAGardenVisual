# stress-relief-game14

Ding - Gukesh, World Championship 2024, game 14, as a notebook page at night. Song: Stress Relief (sped up), 75.02-151.18 s, one constant gain.

    plan.py       beat grid, landings of all 116 plies, captions (every time in the edit)
    hand.py       our own one-line handwriting, pencil strokes that boil, paper grain
    pieces.py     the sketched pieces
    page.py       the page (drawings at a quarter beat = 10.3 per second), camera, lamp, watercolour, page turn
    validate.py   moves, clocks, captions, beats; run before a render
    render.py     --stills=k,k,.. (song beats) | --draft | full, --workers N -> build/edits/stress-relief-game14/
    sound.py      song + pencil sounds; finish.sh runs it and writes edits/private and edits/out
