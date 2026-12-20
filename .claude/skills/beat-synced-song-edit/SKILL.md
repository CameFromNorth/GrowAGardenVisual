---
name: beat-synced-song-edit
description: Use when the user supplies a song or other audio file (mp3, wav, m4a, or a video with sound) for a TikTok, Shorts or Reels edit and wants the best part picked, the track trimmed or levelled, the beats or the drop located, or clips cut to the beat. Typical asks - "şarkıya göre kurgula", "beat'e oturt", "şarkının en iyi yerini kes", "drop nerede", "sync this edit to the song".
---

# Beat-synced song edit

## Overview

Two scripts turn a song file the user gave you into a finished 9:16 edit:

1. `scripts/prep_song.py` finds tempo, beats and the main hit, picks the part worth using, cuts and levels it, and writes a beat grid.
2. `scripts/beat_cut.py` cuts clips and pictures to that grid so every cut lands on a beat, at 1080x1920.

Both need only `ffmpeg` and `numpy`. Run them through `python3`.

**The song is always a file the user put in the project.** These scripts read local files only. Getting the song is the user's part: if the file is missing, ask them to upload it, and do not fetch, rip or download a commercial track from a site or a video on their behalf, whole or in part.

## Where files go

| What | Where | Commit? |
|---|---|---|
| Songs from the user | `music_in/` | never |
| Cut audio and grids | `music_in/prep/` | never |
| Renders that contain a third-party song | `out/private/` (chess project: `out4/private/`) | never |
| Silent renders, shot lists | `out/` | fine |

`music_in/` and `out/private/` are in `.gitignore`. Check `git status` before a commit: no audio and no render with the song in it.

## Workflow

```bash
SK=.claude/skills/beat-synced-song-edit/scripts

# 1. analyse + cut (default: 20 s, main hit at 70 % of the cut)
python3 $SK/prep_song.py music_in/song.mp3 --length 20

# 2. see the shot list before rendering
python3 $SK/beat_cut.py --grid music_in/prep/song_grid.json clips/*.mp4 --out out/private/edit.mp4 --dry-run

# 3. render
python3 $SK/beat_cut.py --grid music_in/prep/song_grid.json clips/*.mp4 --out out/private/edit.mp4
```

Report to the user after step 1: tempo, which seconds of the song were chosen, and where the main hit lands in the cut. Send `music_in/prep/<name>_cut.mp3` so they can hear the choice before a long render.

## prep_song.py

| Option | Use |
|---|---|
| `--length 20` | length of the cut in seconds |
| `--drop-at 0.7` | where in the cut the main hit lands (0-1) |
| `--drop 42.5` | the user named the moment: force the main hit to this song time |
| `--start 30` | the user named the start: force the cut to begin here |
| `--bpm 140` | tempo came out half or double (the report prints both) |
| `--no-normalize` | keep the song's own level; default is -14 LUFS with peaks under -1 dB |
| `--analyse-only` | grid only, no audio written |

The printed `[detected]` / `[forced]` / `[none-found]` tag says how the main hit was chosen. On `none-found` the song has no clear drop and the loudest stretch was used: listen to the cut, or ask the user for the moment and pass `--drop`.

### The grid (`<name>_grid.json`)

All times are seconds. `clip_time` counts from the start of the cut, `song_time` from the start of the song.

| Key | Meaning |
|---|---|
| `bpm`, `beat_period` | tempo and seconds per beat |
| `clip.start`, `clip.end` | the chosen part, in song time |
| `drop.clip_time` | the main hit: put the key moment of the video here |
| `beats` | every beat in the cut: cut points |
| `downbeats` | first beat of each bar (the main hit is one): scene changes, big moves |
| `hits` | strongest single sounds with `strength` 0-1: flashes, zoom punches |
| `song_beats` | every beat of the whole song, for a renderer that takes the full file |

## beat_cut.py

| Option | Use |
|---|---|
| `--before 2 --after 1` | beats per shot before / from the main hit (slower build, faster payoff) |
| `--fit cover` / `contain` | fill the frame and crop, or show the whole picture on black |
| `--flash 0.7` | white flash on the main hit; `0` turns it off; capped at 0.9 |
| `--silent` | no audio track, for a video whose sound is added in the app when posting |
| `--dry-run` | shot list only |

Clips play in the order given and repeat when there are fewer clips than shots. Each clip continues from where its previous shot ended. Pictures are held still. A `<out>.shots.json` with every shot's frame range is written next to the video.

## Defaults for this channel

- Every video is 9:16, 1080x1920. `beat_cut.py` cannot output anything else.
- Structure: calm, readable build-up, the key moment on the main hit, payoff after it. That is why `--drop-at` defaults to 0.7. Keep the build-up to about one event per second.
- A custom renderer (for example `chess-videos/tools/render4.py --music <song> --music-start <s> --music-drop <s>`) takes the original song file plus song-time values: pass `clip.start` and `drop.song_time` from the grid.

## Check before delivering

- `ffprobe` the output: 1080x1920, expected duration.
- Compare the `--dry-run` shot list with the grid: the shot marked `<- main hit` starts at `drop.clip_time` (within half a frame).
- Watch or sample frames around the main hit: the picture changes on the hit, not before it.

## Common mistakes

| Symptom | Cause and fix |
|---|---|
| Cuts feel twice too fast or too slow | Tempo octave. Re-run `prep_song.py --bpm <half or double>` |
| Main hit is on the wrong moment | Detection picked another rise. Ask the user for the second, pass `--drop` |
| `shorter than a ... shot` error | A clip is shorter than one shot. Use more cuts (`--before 1`) or a longer clip |
| Cut starts mid-phrase | Change `--drop-at` so a whole number of bars precedes the hit, or pass `--start` |
| Song file is not there | Ask the user to upload it into `music_in/`; do not go and get it |
