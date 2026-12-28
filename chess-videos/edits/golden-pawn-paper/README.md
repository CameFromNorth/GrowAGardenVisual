# golden-pawn-paper

The story, game and song of `edits/golden-pawn` as a paper collage in stop motion: newsprint of random letters, a printed board taped to the page, scissor-cut
halftone pieces; only the pawn, his track and what he leaves behind are yellow. Charousek - Wollner, Kaschau 1893.
Song: `music_in/high-hopes-sped-up.mp3` **from 10.021 s (0:10) to 37.954 s**, uncut, one constant gain, 180.4 bpm (beat k at .073 + k * .33259 s).
18.fxe8=Q+ lands on beat 96 = 32.00 s of the song (21.98 s of the film), where the bass chorus enters; mate at 25.97 s, end 1.96 s later. The last frame is the first page again.

    plan.py     the film as data: song grid, landings, sheets, counter, strips of words, camera
    paper.py    how paper is made: newsprint, torn sheets, halftone, scissor cuts, strips (from edits/pawn-two-looks/look_a.py)
    stage.py    numba kernels, cut-outs with shadows, marker strokes that are drawn, pages that rip
    render.py   the scenes: --beats 40,96.6 --name x | --draft | --range f0,f1 | --workers N
    sound.py    song + paper, pen and piece sounds; "finals" writes edits/private and edits/out
    check.py    moves, claims, reading times, how often something new happens; "final" also the finished files
    build.sh    everything in order

Paper moves in poses, 15 a second, and lands on the beat. Baked papers are kept in `build/edits/golden-pawn-paper/bake`: delete them after a change in `paper.py` or in the words.
Moves 2 to 8 are not played but shown as seven board sheets (the position after each move) that are torn off, with a counter; 9.Nxf7 Rxf7 and everything after it is played.
Why so: viewers of our best video left between 3.5 and 11 s and right after the mate. Something new happens at least every 1.7 s.

Claims, all proved in `check.py`: see `edits/golden-pawn/README.md` (sources of the game there too). In addition: the counter shows exactly the 8 moves in which he only waits (2-9);
the ring at "he had to stop." is round the king, who stands on f8, straight in front of him.

Fonts: League Gothic, Gloock (SIL OFL 1.1, licences in `fonts/`). The print is invented and unreadable. The version with the song is never committed.
