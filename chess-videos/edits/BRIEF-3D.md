# Common brief for the rich 3D song edits (from 25 December 2026)

Read also `prompts/1-skill-chess-editor.md`. What the owner said on 24 and 25 December counts more than older notes:
- "Cheap" and rejected: flat grey boards with cut-out pieces, thin lines for the mate, drawn anime players, long animation, a mate squeezed into the last two seconds, 0.33 s per move.
- Loved: merry-chessmas (rich world, colour change on the drop, sacrifice as a story), the 3D music box of fools-carousel, the stadium of one-nil, photo pieces of queen-for-king.

Rules
1. **Chess first, picture quality first.** The board fills the picture (full width, about y 480 to 1520), every move from move 1 is shown, at least 0.5 s per move: glide about 0.3 s, then stand. Squares from and to softly lit. Black pieces stand out from dark squares.
2. **A world of its own**: real materials, real light, reflections, contact shadows, depth of field, atmosphere. No plain grey, no clip art, no neon lines as decoration without meaning.
3. **The mate is the strongest picture** and gets 3 to 5 seconds: a real 3D shot, then the board from above so that it can be read (covered flight squares marked by light), then an after-picture.
4. The song: one continuous stretch, no cuts, no pitch or tempo change, constant gain, clearly louder than the piece sounds, true peak at most -1 dB. The sacrifice or the mate sits on the strongest point of the song. Measure the grid first.
5. At most 6 short lines of text, lower case, plain and poetic, true in chess terms, never on a piece. x 60 to 1020, y 150 to 1500, nothing important right of x 960 below y 900. A new open-licence typeface per film.
6. Small at the end: "CamefromXegave", players and year (check them with one web search).
7. No lyrics on screen, no logos, no real faces, no engine-site icons.

Tools
- Blender as a Python module: `build/edits/one-nil/venv` (do not change it; make your own venv the same way from the wheel in the scratchpad `bpy_probe/`). Mitsuba: `edits/photo_set`. Fast way that already gave a loved film in under an hour: **bake** board, pieces (per kind, side, state), light layers and backgrounds in 3D, then composite the board film in Python (`edits/merry-chessmas/`), and render only the sacrifice and the mate as full 3D shots.
- Songs are in `music_in/` (git-ignored). Never commit songs or renders with songs. The main session commits.
- Render frames to disk in resumable chunks. Stop only programs you started.

Delivery to "main" by SendMessage: (1) four full-size stills on one sheet, opening, sacrifice, mate shot, mate from above; go on without waiting; (2) half-size preview with sound; (3) finals `edits/private/<slug>.mp4`, `edits/out/<slug>_sfx.mp4`, `_silent.mp4` after your own check script (moves equal PGN, beats, frame count, decode, song unchanged). Look at your stills as a strict art director first. You cannot hear audio; say so. Short reports, few contact sheets.
