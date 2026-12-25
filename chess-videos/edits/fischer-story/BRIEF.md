# fischer-story: the channel's first long video (brief for both builders)

A landscape **1920x1080, 30 fps** YouTube video of **8:05 to 8:45** (it must pass 8:00), the life of Bobby Fischer told
over his real games. English narrator voice plus short lines on screen, our own music. It is the long sister of the
channel's best Shorts (`edits/queen-for-king`, `edits/fischer-13`, `edits/fischer-byrne-1963`): read their READMEs first,
they are the model for look, words and the way claims are checked.

Two builders work at the same time in this folder and meet in one file, `build/edits/fischer-story/timeline.json`:

- **A, words and sound**: story, narration, voice, music, piece sounds, mix, subtitles, the timeline.
- **B, picture**: the 16:9 look, the renderer that turns any valid timeline into the film, the 3D pictures, stills, preview, film.

Do not commit or push; the supervisor does that. Do not run `setup.sh` or `edits/photo_set/setup.sh`: they are running
already. Wait until `/tmp/claude-0/s/552998735016/scratchpad/setup_main.log` ends with `main exit 0` (A and B) and
`setup_photo.log` in the same folder ends with `photo exit 0` (B, for Mitsuba). Extra Python packages go into `.venv` with pip; say which.
Only these hosts are reachable: github.com and its release/raw hosts, pypi, huggingface.co, lichess.org, explorer.lichess.ovh.
Work files go under `build/edits/fischer-story/` (git-ignored); finished media under `edits/private/` (git-ignored).

## What the owner has said about these films (hard rules)

1. **Chess first.** The flat board with real moves is the main picture almost all the time. The board is always 2D, seen
   straight from above. 3D or drawn pictures are short inserts only (together under about 12 % of the running time, none longer than 6 s).
2. **Look**: black-and-white photo pieces, one accent colour (red), very large tight type, film feel: the look of queen-for-king.
   Nothing exaggerated, no cartoon players, no anime, no 3D world for the game.
3. **Words** must make sense at once: plain everyday words, past tense, short sentences, each following from the one before.
   They may sound like a poem. "he" is always Fischer. No rare words, no name the viewer does not need.
4. **Chess claims must be right.** Before a line calls something a gift or a sacrifice, list the captures and check what came back.
   Every claim about life and games goes into the README under "Claims" with where it was checked.
5. **Moves not too fast**: a move never gets less than 0.5 s; the liked pace is about 0.6 s per move in fast runs.
6. **No phonk.** The sound is present from the first second (no quiet opening).
7. The first picture is a strong object plus a statement, never the start position. After the hook go straight into action.
   Something new on screen at least every 3 to 4 seconds (cut, camera move, line, mark).
8. The film ends within about 5 s after the last line. End card: the last story line and the name **CamefromXegave**. No series number, no "part 1".
9. Viewer data of the Shorts: people leave during quiet opening moves and during a closing picture that stays. Avoid both.

## The story (supervisor's outline; A writes the final words)

Hook question, asked in the first 20 s and answered only at the end: **how did one man beat a whole country at its own game,
and why did he then walk away without moving a piece?**

| # | Chapter | What happens | Board |
|---|---|---|---|
| 0 | cold open, about 25 s | Reykjavik 1972. He is the challenger and takes a pawn nobody takes: the bishop is trapped, game 1 lost. He does not come to game 2. 0-2 against the world champion. Then the question. | Spassky - Fischer, game 1: 29...Bxh2 and the bishop caught |
| 1 | brooklyn | Born 1943, grew up in Brooklyn; at six he learned the moves from the leaflet in a chess set. 1956, age 13: the Game of the Century against Donald Byrne. | D. Byrne - Fischer 1956: 11...Na4, 17...Be6 (the queen left to be taken), the king hunt, 41...Rc2 mate |
| 2 | alone | US champion at 14 (January 1958), grandmaster at 15, the youngest there had ever been. He left school at 16. No trainer team, no state behind him. 1960 Leipzig. | Letelier - Fischer 1960: 21...Rxe3, 22...Rxe3, 23...Qxf4 |
| 3 | the machine | Since 1948 every world champion was Soviet. 1962, Curacao: he said in print that the Soviet players drew quickly with each other to save strength against him; FIDE then replaced the tournament by knockout matches. 1963/64: US Championship 11 wins out of 11. | R. Byrne - Fischer 1963: 15...Nxf2 to 21...Qd7, the commentators next door thought he was losing |
| 4 | the run | 1970-71: 20 wins in a row against the best in the world: 6-0 Taimanov, 6-0 Larsen, then Petrosian 6.5-2.5. | score cards, at most one short fragment |
| 5 | reykjavik | Back to the cold open: 0-2. Game 3 is played in a small back room without audience: his first win ever against Spassky. Game 6: he opens 1.c4, which he almost never played; when it ends Spassky stands and applauds. 1 September 1972: champion, 12.5-8.5. | Fischer - Spassky game 6, the whole game or its second half in full; one moment of game 3 (11...Nh5) |
| 6 | gone | 1975: he does not defend the title; Karpov becomes champion without a move. Twenty years of silence, one rematch with Spassky in 1992, exile. March 2005, on the plane to Iceland: "i hate chess." He died in Reykjavik in January 2008. He was 64: one year for every square. | an empty board, the 64 squares |

Leave his later political statements out. Do not claim to know why he stopped: say what he did and let the last lines carry it.
Every number and date above is from the supervisor's memory: check each one before it is spoken (lichess studies, the existing
READMEs, search excerpts) and write down in the README which could only be checked as an excerpt. Drop or soften what cannot be checked.

PGNs: `edits/games/` has 1956, 1960 and 1963. Fetch the 1972 games (1, 3, 6) from lichess (masters database at
explorer.lichess.ovh, or a lichess study), check them with python-chess against a second source and store them in `edits/games/`.

## The timeline file (A writes it, B renders it)

`build/edits/fischer-story/timeline.json`, written in one piece when complete (write to a temp name, then rename). Times in seconds.
A ply number counts half-moves from the start of the game: ply 1 is White's first move; `start_ply: 20` means 20 plies are on the board.

```json
{
  "fps": 30, "size": [1920, 1080], "duration": 512.4,
  "audio": {"mix": "build/edits/fischer-story/mix.wav"},
  "chapters": [{"id": "ch1", "title": "brooklyn", "kicker": "1943 - 1956", "t0": 25.0, "t1": 118.2}],
  "beats": [
    {"id": "b012", "chapter": "ch1", "t0": 31.20, "t1": 36.85,
     "say": "the narrator's words in this beat",
     "line": "he was thirteen.",
     "accent": ["thirteen"],
     "picture": "board",
     "card": null,
     "shot": null,
     "board": {"game": "byrne-fischer-1956", "flip": true, "start_ply": 20,
               "label": "D. Byrne - Fischer, New York 1956",
               "not_played": false,
               "moves": [{"ply": 21, "t": 32.10, "emph": "none"}],
               "marks": [{"type": "arrow", "from": "e6", "to": "b3", "t0": 33.0, "t1": 35.0}]}}
  ]
}
```

- Beats are consecutive and cover 0 to `duration` without gaps. `line` and `accent` may be null: `line` is the short poem line
  on screen (at most about 6 words), not a subtitle of `say`; `accent` lists the words set in red.
- `picture` is `board`, `card`, `shot` or `black`. `card` = `{"kicker": "NEW YORK, 1956", "title": "the game of the century"}` on black.
  `shot` is one of the five 3D pictures B offers, each usable more than once, always with a slow camera move:
  `boy_king` (a small pawn in front of a giant king), `lone_king` (a king alone in a dark room, a door ajar),
  `queen` (queen portrait), `set_board` (a board set up for a game nobody plays), `sixty_four` (the bare 64 squares from above).
- `board.game` is the PGN file name without `.pgn`. `flip: true` shows the board from Black's side: use the side Fischer plays, the whole game long.
  `moves` are consecutive plies, each played at its `t` inside the beat. `emph` is `none`, `key`, `sac`, `check` or `mate`: B gives
  `key`, `sac` and `mate` a camera landing, so A puts them on a stressed word or a musical accent and uses them sparingly.
  A board beat may have no moves (the position stands while he speaks). If the next board beat of the same game starts at a later
  ply than the last one ended, B shows a visible jump ("move 17"). `not_played: true` marks a line that did not happen.
  `marks` are arrows (`from`, `to`) or squares (`type: "square"`, `from` only) in the accent colour.

## A: words and sound

- `story.json` (your own form) and from it the timeline; `README.md` with the words, the claims and the sources; `check_story.py`
  (all moves legal and consecutive, times rising, no move under 0.5 s, beats without gaps, duration 485 to 525 s).
- Voice: English, calm documentary, about 140 to 155 words a minute, with real pauses. Use the best free voice you can run on CPU
  (Kokoro through sherpa-onnx or kokoro-onnx; Piper only as fallback). Check every line with the Whisper round trip of
  `tools/asr_check.py` / `tools/voice_eval.py` and fix names it mishears (Reykjavik, Spassky, Taimanov, Petrosian, Curacao) by spelling for the ear.
  Before the full narration, write three 15 s samples of the cold open in three different voices to `edits/private/fischer-story_voice_<name>.wav`
  for the owner to choose from; continue with your own best pick.
- Music: our own, made here in code, original (do not imitate an existing song). Sober and cinematic: felt-piano-like notes, soft strings or pad,
  a low pulse; one theme that returns, darker for chapter 3, driving for 4, held breath then release for 5, bare for 6. It ducks under the voice
  and comes up in the pauses and during move runs. Present from second 0.
- Piece sounds on every move (see `sound.py` of the three sister edits), captures and mate heavier.
- Mix: voice clearly in front, integrated loudness about -14 LUFS, true peak under -1 dB. Files: `build/edits/fischer-story/mix.wav`,
  `voice.wav`, `music.wav`, and `edits/private/fischer-story.srt` (subtitles of the narration for the YouTube upload).

## B: picture

- `render.py` renders any valid timeline: `--draft` (960x540), `--range t0,t1` (seconds), `--stills t1,t2,..`, `--workers N`; `build.sh`; `check.py`
  (every text inside a 5 % safe margin, no picture darker than a threshold for more than 1.5 s, frame count matches the duration).
  A full render should take under about 45 minutes on 4 cores.
- 16:9 layout of your design in the queen-for-king look: the board large (about 1000 px), the big line beside it, a small label
  (players, place, year), the current move in notation, a thin chapter/progress mark. Reuse sprites, meshes and kernels of the sister edits.
- Camera: slow drift all the time, landings on `key`/`sac`/`mate`, dives through a piece into `shot` pictures as in the sister edits.
- While A is working, develop against your own `timeline.mock.json` in the same schema (cold open and the start of chapter 1, about 70 s,
  real moves). First deliverable, as early as possible: four 1920x1080 stills in `edits/private/` (board with line, card, a shot, end card).
- When your renderer is done: if A's `timeline.json` and `mix.wav` exist, render the first 75 s from them with sound to
  `edits/private/fischer-story_preview.mp4`; if not, render the preview from your mock without sound and say so. Do not start the full film
  render until the supervisor asks for it.
