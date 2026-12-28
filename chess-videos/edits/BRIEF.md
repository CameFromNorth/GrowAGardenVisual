# Creative song edits: shared brief

Four chess edits for the channel CamefromXegave, one per song the owner sent. Each has its own visual world and must not look
like a recolour of another one or of Stil 4/5. A viewer should know within one second which edit it is.

## Where things go
- Work only in your own folder `edits/<slug>/` (code, script, assets you draw). Read anything else, change nothing else:
  engine2/, engine4/, engine5/, tools/ and their outputs stay as they are. Import from them where it saves time (piece art,
  board maths, move ratings, easing, `engine5/audio5.py` for the song mix); copy into your folder what you must change.
- Song version: `edits/private/<slug>.mp4` (git-ignored). Public: `edits/out/<slug>_silent.mp4`, `edits/out/<slug>_sfx.mp4`.
- Stills and drafts: `build/edits/<slug>/`. Python: `.venv/bin/python`. Stockfish: `vendor/sf`. Don't commit, don't push.

## Hard rules (from the owner)
- 1080x1920, 30 fps, h264 + aac. English on-screen text.
- Every move of the game from move 1, in order, up to the end.
- Only the owner's song. One continuous stretch of it: no cuts, loops, tempo, pitch, EQ, compressor or ducking. One constant
  gain, true peak <= -1 dBTP, about -14 LUFS unless the song is louder by nature. Move sounds sparse and >= 14 LU behind it.
  15 ms fade-in if you start inside the song, short fade-out at the end.
- No puzzle prompts ("find the move", "mate in N?"), no arrow or glow that gives a key move away before it is played.
- About 0.5-0.6 s per move is the pace the owner likes. Faster only for a short run of obvious moves (<= 12 plies, >= 0.29 s).
  Key moves get more time. Moves land on the song's beat; big moments on the song's big moments.
- Pieces and board must be readable at phone size in every frame that matters, whatever the style does.
- Text: short, large, inside the TikTok safe area (keep clear: top 130 px, bottom 330 px, right 110 px for small text), never
  over the action, never two captions at once, on screen long enough to read. No lyrics on screen.
- Every claim must be true: names, year, result, engine statements (check with Stockfish at depth >= 24).
- Nothing copied: no chess.com logos/icons/UI, no game, film, anime or car brand names, logos, characters or catchphrases, no
  portraits or likenesses of real people. Draw everything yourself. Small "CamefromXegave" credit on the last card.

## What good looks like
- The first frame is already striking and the first 2 seconds make you stay. The end loops cleanly into the start.
- One strong idea carried through all of it: board, pieces' motion, captures, checks, captions, transitions and end card all
  belong to the same world. Not a filter on a normal board.
- Build-up, peak, release. Leave quiet moments so that the peaks hit.

## Working order (fast, without losing quality)
1. Measure the song: exact beat times (not only an average), sections, where your big moments go. My rough numbers are in your task.
2. Look and storyboard: about 10 full-size stills over the whole edit. Look at them critically, fix. Then message "main" with
   the path of a contact sheet and carry on without waiting; notes may come in while you work.
3. Low-res draft (1 worker), check motion and timing, fix.
4. Full render. The machine has 4 cores shared by four agents: take the lock for full renders with
   `flock /tmp/claude-0/s/831845427474/scratchpad/render.lock <command>` and use 4 workers inside it; outside the lock use 1 worker.
   Make the renderer quick (cache static layers, work in uint8/float32 numpy or cv2; aim for >= 5 fps with 4 workers).
   Run long commands in the background.
5. Check: plies legal, in order, final position equals the PGN; landings against the beats; song offset, gain, peak; 0 decode
   errors; look at a contact sheet and at 10 or more full-size frames of the FINAL file.
Final report, short: files, timing table, what you checked, known flaws. Say plainly what you did not check.
