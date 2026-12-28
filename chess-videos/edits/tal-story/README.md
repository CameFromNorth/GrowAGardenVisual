# tal-story

The channel's second long film: Mikhail Tal, who left the hospital a month before he died, to play chess. 1920x1080, 30 fps, about 8 minutes, the narrator in the owner's cloned voice, our own music.
Same look and same pipeline as `edits/fischer-story` (read its README for how everything works); the code was copied and adapted, that folder is not touched.
What the film claims and where it was checked: `SOURCES.md`.

    story.py        the whole story as data: words, lines on screen, moves on words, PASSAGES = the five stretches for Shorts; prints the script, writes story.json
    clone.py, pick.py, voice.py, clean.py   the narrator (private: nothing made from the owner's recording is committed)
    timing.py       story + length of every sentence -> beats, moves, marks (sentences not spoken yet: estimated)
    music.py        the score: a lament in E minor in three-four time, G major when a sacrifice works and at the end
    sound.py        voice, music, piece sounds, mix, captions.srt, and last timeline.json;  --part 62 = only the opening
    check_story.py  moves legal and consecutive, times, reading time, shares, the claims about the games counted on the board
    shots.py, photo.py   the 3D pictures: ward, visit, empty, knight (new), boy_king (plates of film one)
    render.py, check.py, tl.py, board.py, draw.py, film.py, layout.py, vertical.py   the picture, as in film one

New against film one: lines on screen stand in story.py beside the words ("he *left* it there.", red between stars; a later line hangs on a sentence "2" or a word "1@loud"), so there is no screen.py and no pace.json;
marks hang on words, too.

    P=.venv/bin/python; C=build/clone-venv/bin/python; S=edits/tal-story; B=build/edits/tal-story; R=build/edits/fischer-story/ref/owner_clean.wav
    $C $S/clone.py $R --share 1/2 & $C $S/clone.py $R --share 2/2       # two takes of every sentence, about 65 minutes on 4 cores with nothing else running
    $P $S/pick.py                                                       # chooses; sentences without a good take go to again.txt
    $C $S/clone.py $R --takes 3 --more $B/voice_clone/again.txt         # then pick.py again; what stays wrong after that is reworded in story.py
    build/edits/photo_set/venv/bin/python $S/photo.py all --spp 14      # the 3D pictures, kept between runs
    $P $S/sound.py                                                      # timeline.json, mix.wav
    $P $S/check.py && $P $S/render.py --workers 4 --dst edits/private/tal-story.mp4 && $P $S/check.py --film edits/private/tal-story.mp4

Links in build/edits/tal-story (as in film one's build.sh): mesh and sprites -> ../queen-for-king/, lite -> ../money-carlsen/mesh, plates/boy_king -> ../../fischer-story/plates/boy_king.

Finished 28 December 2026: 496.97 s, 14909 frames. Rendered in three ranges (`render.py --range a,b --audio none`), joined, then mix.wav as AAC 256k; `edits/private/tal-story.mp4`, `tal-story_upload.mp4` (libx264 crf 20, maxrate 5.8M), `tal-story.srt`.
Mix -16.0 LUFS, true peak -3.2 dB after AAC (the limiter stands at -3.8: with -2.8 the AAC peaked at -1.1).
`asr_mix.py MIX.wav CLIPS.json`: Whisper over the finished mix, sentence by sentence; every one of the 122 has to come back right.
