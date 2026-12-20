# ai-chess engine (3D)

51 s vertical short (1080×1920, 30 fps). Blocky voxel characters (AI assistants with monitor heads, two
suited humans) play chess in a dark timber library. Three.js r187 runs in headless Chromium (SwiftShader) through
Playwright. Every frame is a **pure function of time**, so frames can be rendered in any order by parallel workers.

Everything is built in code: pixel skins, brand-mark screens, set textures, chess pieces and props. There are no
image, model or audio assets from the reference.

```
src/main.js            frame loop: timeline -> shot module -> picture box -> post -> composite -> overlay hook
src/boxes.js           picture-box presets + per-shot rule (+ animated crop helpers)
src/overlay.js         2D layer (sidebar, captions, 2D board) — owned by the 2D teammate (stub here)
src/stub_timeline.json demo timeline (engine tests)
src/shots/*.js         one module per shot id (s01.js … s36.js), plus demo_* examples and test_* rigs
src/kit/               blockchar, poses, cast, pixel (screens), chess3d, env_library, stage, camera, props,
                       post, fx, core, materials, weather
render/                still.js, render.js (parallel), mux.js, sheet.js, server.js, lib.js
```

## Commands

```bash
npm run still -- --t 12.3 --out build/stills/x.png [--scale 0.5]      # one frame of the real timeline
npm run still -- --shot s06 --p 0.5 --out ...                         # by shot id / progress
npm run still -- --test test_ref --v r18 --box late --tl 0,1 --out ... # test rig, variant, picture box, local times
npm run render -- --workers 4 [--from 0 --to 20] [--scale 0.5] --out build/film.mp4
AC_TIMELINE=stub npm run render -- --workers 4 --out /tmp/.../demo.mp4   # force the demo timeline
```

Timeline selection:
- `build/timeline.json` (from the audio teammate) is used if it exists; otherwise `src/stub_timeline.json`.
- `AC_TIMELINE=stub`, or a path relative to the project, overrides this. In the page itself, the `?tl=/path` URL
  parameter does the same.
- Heavy scratch (frames, test renders) goes to `$AC_SCRATCH` (default `/tmp/claude-0/s/885931896818/scratchpad/3d`).
- `build/`, `node_modules/` and `frames/` are git-ignored. Never run `playwright install`.

## Timeline convention

```
{ fps, width, height, duration,
  shots: [{ id, start, end, words: [...], kind?, box? }], ...anything else }
```

- The shot whose `[start, end)` contains t is rendered by `src/shots/<id>.js`.
- **Missing module ⇒ placeholder** (red cube with the id). The overlay can paint its own placeholder through
  `drawPlaceholder`.
- `kind: board | title | edit` shots are drawn by the 2D layer on top; a 3D module is optional for them.

## Writing a shot

```js
// src/shots/s06.js
import * as THREE from 'three';
import { buildTableStage } from '../kit/stage.js';
import { Poses, over, mix } from '../kit/poses.js';
import { aimAt, focusOn, frontOf, shake, applyShake, zoomPunch } from '../kit/camera.js';
import { makeKeys, holdItem, hangItem } from '../kit/props.js';
import { PUZZLE_FEN } from '../kit/chess3d.js';

export default {
  id: 's06',
  box: 'early',                 // optional: 'early' | 'late' | 'full' | {x,y,w,h} (default: rule in boxes.js)
  // boxAt: (tl, dur, t) => squeezeBox(t),   // optional animated crop (see Picture box)
  build(ctx) {                  // once per shot (ctx.aspect = picture-box aspect, ctx.shot = timeline entry)
    const st = buildTableStage(ctx, { mood: 'warm', W: 'dad', B: 'man', fen: PUZZLE_FEN, look: 'close' });
    const keys = makeKeys(); holdItem(st.B, keys, 'R');
    return {
      scene: st.scene, camera: st.camera, post: st.post,   // post: overrides of POST_DEFAULTS (post.js)
      update(tl, dur, ctx) {    // every frame; tl = seconds into the shot. Must be a pure function of tl.
        st.update(tl);          // library flicker/dust + chess.reset() (pieces back to FEN squares)
        st.B.setPose(over(Poses.sit(tl), { armR: [2.05, 0.22, 0], headY: 0.12 }));
        hangItem(keys, Math.PI / 2 - 0.35, 0.08 * Math.sin(tl * 3), [0.12, -0.08, 0]);
        const cam = st.camera; cam.fov = 36;
        aimAt(cam, frontOf(st.B, 2.8, { side: 0.2, up: 0.1 }), st.B.headWorld(), { sy: 0.42, sx: 0.66 });
        focusOn(cam, st.B.faceWorld());
      },
    };
  },
};
```

Rules:
- Order inside `update`: `st.update` → poses → piece moves / `holdInHand` / `hangItem` → camera last.
  Attachments read the posed hand.
- `aimAt(cam, pos, target, {sx, sy, roll})` puts the target at screen fraction (sx, sy), where sy is measured from
  the top. It also records the autofocus depth. Call `focusOn(cam, point)` afterwards to focus elsewhere.
- Examples: `src/shots/demo_wide.js`, `demo_gpt.js` (screen swap, zoom punch, shake), `demo_knight.js` (reach,
  hand-off into the fist, highlight). Composed reference imitations are in `src/shots/test_ref.js`.

## Coordinates (metres, +Y up)

| thing | value |
|---|---|
| room | `ROOM.half` 3.84 (walls at x/z = ±3.84), height 4.32; block = 0.96 m |
| table | top y = **0.92**, size 1.9 (x) × 2.1 (z), centre (0, 0.92, 0) — `TABLE` in env_library.js |
| seats | `TABLE.seats.W` x = **+1.15**, faces −X (white) · `TABLE.seats.B` x = **−1.15**, faces +X (black); seat top 0.52 |
| board | centre `TABLE.boardCenter`; stage uses `whiteAt:'+x'`, so rank 1 is nearest the W seat. Files a→h run world +z→−z (the a-file is on white's left) |
| square | 0.135 m (board ≈ 1.16 m with border) · `chess.squareWorld('e4', out, yAbove)` |
| character | 1.92 m tall standing; 1 skin pixel = `PX` 0.06 m; `HIP_Y` 0.72; sitting drops 0.6 |
| empty seat | `W: null` / `B: null` hides that chair, so the camera can sit there |

Wall clearance: the shelves on the ±Z walls stick out to |z| ≈ 3.44. **Keep cameras inside |x|, |z| < 3.3**, or
the camera ends up inside a shelf (you will see a brown blur). The chairs have tall backs: a camera behind a seated
character at seat height sees the chair back.

## Kit API (short)

**blockchar.js** `makeBlockChar(spec)`. Usually through `cast.js` `makeCast(name, overrides)`.
- Placement and pose: `ch.place(x, z, yaw, y)`, `ch.sitAt`, `ch.yawTo`, `ch.setPose(pose)`, `ch.pose()`.
- Aiming: `ch.lookAt(world, w, {maxYaw, maxPitch})`, `ch.aimArm('L'|'R', world, w)`.
- Anchors: `ch.hand(side)` (Object3D), `ch.handWorld(side)`, `ch.fistTopWorld(side)`, `ch.headWorld()`,
  `ch.faceWorld()`, `ch.chestWorld()`, `ch.shoulderWorld`.
- Look: `ch.setScreen(name | canvas, glow)` and `ch.setScreenGlow` (monitor heads), `ch.setRim(strength, color)`,
  `ch.setRimWidth`, `ch.setVisible`.
- Rig: limbs bend only at shoulder and hip. Arm pose arrays are `[raise forward, spread out, twist]` in radians.
  Leg arrays use the same order.

**cast.js** — presets:

| preset | design |
|---|---|
| `chatgpt` | charcoal suit, mint knot mark, glowing green tie, green rim |
| `claude` | orange hoodie, dark cap, grey face, amber eyes |
| `gemini` | grey-violet body, rainbow CRT |
| `grok` | grey mottled mask head, black suit, white gloves |
| `deepseek` | blue, whale mark. For the reference's look, `ch.setScreen('eyes_blue')` gives two tall blue bars |
| `playerA` = `man` | The Man: black hair, purple eyes, grin, salmon tie |
| `playerB` = `dad` | Dad: brown hair, blue eyes, black tie |

**pixel.js** screens (pixel art drawn in code), for `setScreen`:
- marks: `gpt`, `gpt_alert`, `gemini`, `whale`, `rainbow`
- symbols: `alert` (!!), `question`, `x`, `heart`, `check`, `off`
- eyes: `eyes_green`, `eyes_blink`, `eyes_happy`, `eyes_amber`, `eyes_blue`
- `registerScreen(name, w, h, draw)` adds more.

**poses.js** — pure functions `Poses.name(t, opts)` → pose:
- seated and standing: `stand`, `idle`, `sit({lean, arms: 'table'|'lap'|'down'})`, `leanIn({amount})`,
  `lookBoard`, `standUp`
- arms and hands: `point`, `reach({hand, p})`, `holdUp({hand, height})`, `place({p, slam})`, `armsCrossed`,
  `shrug({p})`, `facepalm`, `celebrate`
- head: `headTilt`, `nod`, `shakeHead`, `think`
- motion: `walk`, `run`, `float`, `fall`, `startle({p})`
- Combinators: `over(base, partial, w)` (override), `mix(a, b, w)`, `add(base, delta, w)`.

**chess3d.js** — `makeChessSet({fen, whiteAt, square, pieceScale})`. Staunton lathe pieces with a modelled knight,
ivory and black clearcoat with gold rings.
- `cs.at(sq)`, `cs.byId['wn_g1']`, `cs.pieces`, `cs.reset()`.
- `cs.movePiece(obj, from, to, p, {style: 'arc'|'slide'|'hop'|'slam'})`.
- `cs.applyMoves([{from, to, t0, t1, style}], t)` handles captures.
- `cs.holdInHand(obj, ch, side, {mode: 'fist'|'pinch', yaw})`.
- `cs.highlight(sq, color, strength)`, `cs.clearHighlights()`, `cs.squareWorld(sq, out, y)`.
- FENs: `PUZZLE_FEN` (the story position), `START_FEN`, `parseFEN`.

**env_library.js** — `buildLibrary(ctx, {scene, mood, shadows, books, dust, haze, lanternLights})`.
- Methods: `lib.setMood(name | {from, to, k})` blends moods; `lib.post(mood)` gives the matching grade;
  `lib.update(t)`; `lib.setShadowFocus`.
- Moods: `warm`, `green`, `purple`, `gold`, `blue`, `neutral`.
- Handles: `lib.lights` (`spot`, `fillA`, `fillB`, `rim`, `rim2`, `hemi`, `lanterns`, `haze`), `lib.materials`,
  `lib.chairs`, `lib.books`.

**stage.js** — `buildTableStage(ctx, {mood, W, B, fen, look, post, library, chess})` → `{scene, camera, lib, chess,
W, B, post, TABLE, update(t)}`.

**camera.js** — moves:
- `LOOK.wide | medium | close | macro` are DOF presets. Merge them with `look(...)`.
- `lens(cam, mm)`.
- `shake(t, {t0, amp, decay})` + `applyShake(cam, s)`.
- `zoomPunch(t, t0, {amount})` and `zoomIn` return FOV multipliers.
- `orbit(center, r, yaw, pitch)`, `frontOf(ch, dist, {side, up})`.
- Re-exported: `aimAt`, `focusOn`, `handheld`.

**props.js** — `makePixelItem(rows, palette, opts)` builds voxel sprites. Ready-made: `makeKeys()` (house keys:
ring, two keys, red tag) and `makeSyringe()` (spare).
- `holdItem(ch, item, side, {offset, rot})` parents the item to the hand.
- `hangItem(item, yaw, swing, worldOffset)`, called per frame, keeps a dangling item upright.

**post.js** — `POST_DEFAULTS`.
- Settings: `exposure`, `toneMapping` (`'neutral'` default, `'aces'`, `'agx'`), `bloomStrength`, `bloomRadius`,
  `bloomThreshold`, `vignette`, `saturation`, `contrast`, `shadowTint`, `highlightTint`, `grain`.
- DOF settings: `dof: {aperture, maxBlur, range, focus}`, or `false`.
- A shot returns `post` overrides. Per-frame changes go in `ctx.post` inside `update`.

- Grade `smear: [dx, dy]` (output px at 1080 scale, set per frame in `ctx.post.smear`): directional motion blur
  for whip pans (`smearPx(vel, fov)` from shotkit gives the value).

**Story shots (phase 2)**
- `story.js` — `storyStage(ctx, {mood, W, B, gpt:'standing'|null, keys, keysHand, look, post})`: the library
  table in OUR position at the shot's absolute time. Per frame: `S.begin(tl)` (fx + `storyBoard`), then pose,
  `S.keys(tl, …)` for the Man's keys, camera. `S.abs(tl)` = film time; `S.words` = this shot's words.
- `shotkit.js`
  - `talk(words, t)` / `wordPulse`: accent envelope on word onsets (no mouths; drive head and arm beats).
  - `whip(t, t0, dur, amount)` and `smearPx`: whip pans.
  - `camPose` / `setPose` / `lerpPose` / `poseFrom`: build A/B camera poses and blend them (slerp).
  - `topDown(...)` and **`matchBoard2D(cam, chess, boardShotModule, {box, fov})`**: a straight-down, keystoned camera
    whose board image matches the 2D lead's board shot's FIRST frame. It reads `spec.cam[0]`, `clip` and `box` from
    his module. s04 → s05 and s17 → s18 use it, so if he re-frames, our endings follow automatically.
  - `storyBoard(chess, t)` with `STORY_MOVES` (Qxc6 at 19.65, bxc6 at 20.6).
- `talker.js` — `talkerShot({id, who, mood, cam(u), pose(tl, accent, u, wp)})`: the AI in Dad's seat talking to
  camera across the board (s10 s12 s14 s16).
- `env_house.js` — `buildHouse(ctx)`: the snowy brick house set (s03).

## Picture box (letterbox)

The reference keeps the 3D image in a box with black elsewhere. Numbers come from `ref/analysis/REFERENCE.md` §2:

| time | box |
|---|---|
| 0–18.02 s | 1080×1288 at y=326 (`early`) |
| 18.02–18.27 s | symmetric squeeze, ease-out |
| 18.27–end | 1080×1080 at y=420 (`late`) |

How the box is chosen:
- A shot picks its box with `box` in the module, or `box` on the timeline entry. Otherwise the rule applies: start <
  18 s → early, else late.
- The GL canvas is sized to the box, so the camera aspect equals the box aspect. That is 0.84 early and 1.0 late.
  Frame for that aspect.
- Animated crop: export `boxAt(tl, dur, t)` from the module. The image renders at the static `box` and is clipped to
  `boxAt`'s rect. For the reference squeeze in shot s17, use `box: 'early', boxAt: (tl, d, t) => squeezeBox(t)`
  (helpers `lerpBox` and `squeezeBox` are in boxes.js).
- The overlay receives `box` (the visible clip) and `renderBox`.
- The 8.83–9.52 s title card has a black picture. Leave `s09` without a 3D module, or render black; the overlay
  draws the words.

## Look

- **Lighting**:
  - a shadowed key spot over the table
  - short-range point lights behind each seat for rim light
  - wall-wash fills near the walls (mood colour)
  - lantern point lights
  - PMREM environment from warm panels
  - exp fog, a haze cone and dust motes
- **Characters**: inverted-hull outline at constant screen width (`rim`), a painted emissive layer (`glow`) for ties
  and eyes, and emissive monitor screens.
- **Post**: MSAA HDR → DOF (autofocus from `aimAt`) → bloom (local-contrast bright pass) → Neutral tone map → grade
  (vignette, tints, grain).
- **Colour**: always write colours as sRGB hex strings. `pixel.js` `rgb()` parses them; do not use
  `new THREE.Color(hex).r` for canvas paint, because that is linear.
- Moods map to the reference's grading: setup is warm, DeepSeek and Gemini are cooler (purple or blue), Claude is gold
  and ChatGPT is green.

## Performance (measured)

- Full res 1080×1920, MSAA 4, DOF and bloom on, 4 workers on a 4-core box (SwiftShader).
- Stub demo, 270 frames: **0.29 s/frame wall** (1.3 min for 9 s), about 1.1 s/frame per worker.
- The full 51.5 s film (≈1545 frames) should take ≈ 7.5 min.
- The first frame of each shot costs about 1–2.5 s extra (build, texture upload, shader compile).
- Shadows are 2048 for the spot only. Book and haze instancing keep draw calls low.

## Pitfalls

- Parent world matrices can be stale inside `update`. Kit helpers use `updateWorldMatrix(true, false)`; do the same
  in custom attach code.
- `chess.reset()` (inside `st.update`) puts every piece back each frame. Re-apply moves and `holdInHand` every
  frame, after `st.update`.
- Bright emissives: keep screen glow at about 1.0–1.3 and rim strength at or below 1.0, otherwise bloom turns
  them white.
- A camera inside a shelf or behind a chair back shows a blurry brown slab. Move it or pass `null` for that seat.

## Polish-round additions
- **Audio mux**: `render/mux.js` / `render.js` mux the audio lead's finished `build/mix.wav` directly
  (`-map 0:v -map 1:a -c:a aac -b:a 256k -shortest`, `-ss from` for partial ranges). `--stems` (or a missing
  mix.wav) falls back to re-mixing narration/music/sfx here.
- **Moods** (`env_library.js`): extra keys `wood` (tints every `userData.wood` material), `glow`/`glowK` (lantern core
  colour), `lampTint` (ceiling lamp emissive tint, so green/blue moods have no amber points). Missing keys come from
  `MOOD_DEF`, so blended moods work.
- **ChatGPT rim**: off in warm shots, half width elsewhere (`story.js`); casing `#262b31`.
- **`S.lightFace(target, from, intensity, {up, dist})`**: per-frame point light on a face (story.js).
- **`makeArmProp({skin, sleeve, cuff, scale, len})` / `hangAt(item, point, yaw, swing, roll2)`** (props.js): a detached
  arm (fist + cuff + sleeve) placed with `aim(fist, dir, roll)`, for cheated hero hands (s01, s02, s06); keys hang
  from `fistWorld()` minus world Y.
