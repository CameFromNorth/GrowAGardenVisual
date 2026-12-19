# Engine reference — "The Chained One — Part 1"

Procedural 3D short (99 s, 1080×1920, 30 fps) rendered offline with Three.js (r187, npm `three`) in
headless Chromium (SwiftShader, no GPU). This doc + the code is all you need to add a shot.

## Quick start
```
npm run audio                                  # TTS (Kokoro af_heart) -> build/timeline.json, build/narration.wav
npm run still -- --shot s04 --p 0.5 --scale 0.5 --out build/stills/s04.jpg
npm run still -- --t 12.3 --out build/stills/x.png        # absolute time; --t 1,2,3 renders several
npm run still -- --test test_cast              # render a non-timeline test module (src/shots/test_*.js)
npm run sheet [-- --shots s04,s05 --scale 0.4] # build/sheet.jpg, 2 frames/shot (25%, 75%), labelled
npm run render [-- --from 13.4 --to 24.3 --scale 0.5 --workers 4 --out build/x.mp4 --keep]
```
`render` writes JPEG frames to the scratchpad (`$FA_SCRATCH/frames/<name>`, deleted unless `--keep`), then
ffmpeg → libx264 crf 17 slow yuv420p +faststart, AAC 192k. Audio = `build/narration.wav` (0 dB) +
`build/music.wav` (−16 dB, plus sidechain ducking under the voice) + `build/sfx.wav` (−8 dB) when present,
loudnorm −14 LUFS. `node render/mux.js --video in.mp4 --out out.mp4 [--from --to]` re-muxes audio only.

Measured: ~1.0 s/frame single page at 1080×1920 (s01), **~0.31–0.34 s/frame wall with 4 workers**
(s01–s03 incl. 60-person crowd) → full film ≈ 17 min. Determinism: same frame rendered fresh vs after
other frames differs in ≤ 43 of 518k pixels (SwiftShader additive-blend noise), visually identical.

## Files
- `src/main.js` engine (timeline → shot, post, overlay composite). `window.renderFrame(t)`, `window.captureFrame(t,type,q)`.
- `src/overlay.js` captions (one word at a time), s01 hook headline, s25 end card, placeholder label.
- `src/kit/core.js` RNG, math, easing, keyframes, subCut, caches, canvas textures, `aimAt`.
- `src/kit/character.js` rig, presets, `Poses`, `randomTownsperson`. `src/kit/faces.js` painted faces.
- `src/kit/props.js` lantern, broom, staff, torch, street lamp, bunting, banner, `keepUpright`, `pendulum`.
- `src/kit/beasts.js` fire fox, storm hawk, stone bear. `src/kit/fx.js` particles, glow, god rays, lightning, shake.
- `src/kit/env_square.js` Eldermoor square. `src/kit/post.js` bloom/tone map/grade.
- `src/shots/sNN.js` one per shot. Missing file ⇒ labelled red-cube placeholder (film always renders).
- `tools/narration.py` TTS + timeline. `render/*.js` still/sheet/render/mux/server.

## Writing a shot
```js
// src/shots/s04.js
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright } from '../kit/props.js';
import { ease, invLerp, lerp, aimAt, V3, subCut } from '../kit/core.js';
export default {
  id: 's04',
  build(ctx) {                       // called once (lazily, cached per worker); may be async
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0,0,5], shadowRadius: 14 });
    const camera = new THREE.PerspectiveCamera(45, ctx.aspect, 0.1, 2000);
    const kid = makeCharacter('bakerSon').place(0, 4.9, 0, sq.daisTop); scene.add(kid.root);
    return {
      scene, camera,
      post: { bloomStrength: 0.7 },  // static overrides of POST_DEFAULTS (or set ctx.post.* in update)
      update(t, dur, ctx) {          // t = seconds since shot start. MUST be a pure function of t.
        sq.update(t);
        kid.setPose(Poses.idle(t)); kid.setExpression('happy', t);
        aimAt(camera, V3(0, 2, 9), kid.headWorld(), { sy: 0.4 });
      },
      // optional: overlay(g2d, t, dur, ctx) draws 2D on top (before captions); ownCard (s25 only)
    };
  },
};
```
Rules: **no Math.random, Date, performance.now, rAF, or state carried between frames.** Every frame may be
the first one rendered in a fresh worker. Use `makeRng(seed)` / `hash01()` / `noise1()` for variation, and
compute everything from `t` (tweens, `keyframes`, `spring`, stateless particles). Internal cuts:
`const c = subCut(t, dur, [0, 0.45, 1]); if (c.index === 0) {...}` (c.t, c.p = progress in cut).

`ctx`: `{ THREE, renderer, W, H, aspect, scale, timeline, fps, shot (timeline entry: id,start,end,line,words), t (abs),
frame, post (mutable, reset each frame), cache (Map shared by shots in the same worker) }`.
`ctx.post` fields (post.js `POST_DEFAULTS`): exposure, bloomStrength, bloomRadius, bloomThreshold (HDR, 0.9),
vignette, saturation, contrast, shadowTint, highlightTint, grain, fade (0..1 to black), lift.

## Framing (vertical 9:16)
- Captions sit at **62 % height** (band ≈ 55–70 %); s01 hook headline at 12–22 %. Keep faces at **35–45 %** height,
  subjects in the central 70 % width. `aimAt(cam, pos, subjectWorld, {sx:0.5, sy:0.4, roll})` places a world point
  at a normalized screen position — use it instead of `lookAt`.
- Horizontal FOV is narrow: at 4 m with vfov 44° the frame is only ~1.8 m wide. Use vfov 40–52°.
- Keep the camera always moving a little (`handheld(t, 0.03)` from fx.js, slow push/track).

## Units & coordinates
Metres, Y up. Characters face +Z at yaw 0; character's LEFT = +X. `char.place(x, z, yaw, y)`; yaw that faces a
point: `char.yawTo(x,z)`. Adult ≈ 2.1 m (scale 1), kids ≈ 1.6–1.7 m (scale 0.8, headScale 1.2, legScale 0.86),
smallBoy ≈ 1.25 m. Square: Great Tree trunk at origin (radius ≈ 2.4–3.2 m at ground), dais top y = `sq.daisTop` (0.55),
radius 6.2 (lower step to 7.5). Front of the tree / child line faces **+Z (south)**. Temple facade NORTH (z≈−34, door
`sq.temple.door`, rose window `sq.temple.rose`). Royal keep EAST (x≈36) with balcony `sq.balcony.position` (y≈7.6,
faces −X / the tree). Houses ring r≈35–47, street lamps r=22, moon NW-high (`SQUARE.moonDir`).

## Characters (`kit/character.js`)
Presets: `elin, bakerSon, dukeDaughter, smallBoy, highPriest, king, richKid1 (red, spiky black hair, navy cloak),
richKid2 (purple gown, blonde bun), richKid3 (teal vest, curly)`. Crowd: `randomTownsperson(seed, {child, rich})`.
Custom: `makeCharacter({ ...PRESETS.elin, hair:{style:'long',color:'#333'} })` — spec fields documented above `makeCharacter`
(hair styles: messy, curly, long, bowl, short, bun, spiky, sides, none; accessories: cloak, mantle, apron, gown, robe,
crown, mitre, circlet, scarf, beard, hat{kind:hood|cap|kerchief|brim}).
Character API: `root` (add to scene), `place()`, `setPose(p)`, `setExpression(name, t, {look:[x,y], blink})`
(blinking is automatic & deterministic from t), `lookAt(worldVec3, weight)` (after setPose), `hand('R'|'L')`
(prop anchor group; −Y runs down the forearm), `headWorld()`, `faceWorld()`, `height`, parts: `head, neck, spine,
arms.L/R.{shoulder,elbow}, legs.L/R.{hip,knee}, acc.cape`.
Expressions: neutral, happy, laugh, smirk, sad, tearful, scared, awe, cold, stern, determined, closed/eyes-closed,
pale (drained colour), surprised. (Test sheet: `npm run still -- --test test_faces`.)
Poses (pure; return pose objects): `Poses.idle(t,{seed,amp})`, `walk(t,{speed,amp})`, `run`, `raiseArms(t,{which,amount})`,
`holdLantern(t,{hand,height:'low'|'chest'|'high'|'both'|'bothHigh'})`, `point(t,{hand,raise,spread})`, `laugh`, `cheer`,
`bow(t,{amount})`, `kneel(t,{amount})`, `tremble(t,{amp})` (additive), `fall(t)`, `clutch(t)`, `slump(t,{amount})`.
Combine: `Poses.over(base, layer, w)` (replace limbs present in layer), `Poses.mix(a,b,w)`, `Poses.add(a,b,w)`.
Raw pose keys: bodyX/Y/Z, bodyRX/RY/RZ, spineX/Y/Z (X+ = lean forward), headX/Y/Z (X+ = nod down, Y+ = turn to own
left), armL/armR = [raise fwd, spread out, twist (− = elbow bends inward), elbow], legL/legR = [swing fwd, spread, knee],
kneel 0..1, cape, skirt. Test sheet: `--test test_poses` (`--tl 1` for page 2).

## Props (`kit/props.js`)
`makeLantern({light, size, range, power, seed})` → `{group, setGlow(v 0..1+, t)}`; origin = hang ring.
Attach: `char.hand('R').add(l.group)` then every frame `keepUpright(l.group, swingX, swingZ)` (use `pendulum(t, amp, freq, seed)`)
and `l.setGlow(v, t)` (0 = dark unlit glass). Only give lanterns `light:true` when they light faces in frame.
Also `makeBroom()`, `makeStaff()` (origin = grip; rotate as needed), `makeTorch()`, `makeStreetLamp()`, `makeBunting(lines)`, `makeBanner()`.

## Beasts (`kit/beasts.js`) — stable API, visuals may be refined
`makeFireFox({scale, light})`, `makeStormHawk(...)`, `makeStoneBear(...)` → `{ group, update(t, state), height, anchors.head }`.
Origin at feet, facing +Z. state: `glow 0..1, bow 0..1, walk 0..1, look:[yaw,pitch]`; hawk also `flap, fly`; bear `headDown`.
Sizes at scale 1: fox ~1.0 m tall, hawk ~0.9 m (wingspan ~2.4 when spread), bear ~2.6 m.

## FX (`kit/fx.js`)
`makeParticles({kind:'firefly'|'snow'|'ember'|'dust'|'sparkle'|'rise'|'static', count, seed, center, box, colors, size (world m),
speed, amp, intensity (>1 blooms), opacity, positions})` → `{points, update(t), opacity=, intensity=}` — GPU, stateless.
`makeGlowPoints(positions, opts)`, `glowSprite(color, size, opacity)`, `makeGodRay({from,to,r0,r1,color,intensity})`,
`makeLightning(from, to, {seed})` → update(t, strength), `makeRing()` shockwave, `shake(t, amp, freq, seed)`, `handheld(t, amp)`.
Core: `ease.*`, `tween`, `keyframes([[t,v,'ease'],...], t)`, `spring(t)`, `subCut`, `smoothstep`, `noise1/wobble`, `makeRng`.

## Square (`kit/env_square.js`)
`const sq = buildSquare(ctx, { scene, shadowCenter, shadowRadius, houses, mountains, temple, keep, bunting, lamps, fireflies,
treeLanterns, leavesPerCluster })` — sets fog, background, sky, lights. Per frame: `sq.update(t)`.
Handles: `daisTop, daisRadius, trunkRadius, balcony{position,yaw}, temple{door,steps,rose}, lights{hemi,moon,treeTeal,treeGold,
warmL,warmR,templeL}, tree, houses, lamps, setTreeGlow(v), setLanternSwing(v)` (1 breeze, 4+ trembling ground),
`setShadowFocus(center, radius)` (tight radius = sharper shadows), `daisSpots(n,{radius,a0,a1})` → standing spots
(angle 0 = front/+Z, yaw faces outward), `populateCrowd({count,rMin,rMax,a0,a1,seed,childFrac,richFrac,face,exclude})`
→ `crowd.update(t, {mode:'idle'|'watch'|'cheer'|'laugh'|'gasp', amount, look:[x,y,z]})`, `crowd.members[i].ch`.
Shots can override light intensities after `sq.update(t)` (it rewrites teal/gold each frame), or hide lights at build
time with `.visible = false`.

## Performance do's / don'ts
- Point lights cost every lit fragment. Keep ≲ 10 visible point lights per shot (square has 5; each beast 1; lanterns only if needed).
  Don't toggle light `.visible` per frame (shader recompiles) — set at build time, vary `.intensity`.
- Crowds: 40–60 characters are fine (~0.33 s/frame wall). Share materials via `mat()`/`rbox()` caches — never mutate
  a cached material; use `mat.unique()` for animated ones.
- Large emissive areas + bloom wash the frame; keep emissive colours saturated and < ~2× unless meant to glow hard.
- First frame in a worker pays build cost (~1–2 s). Workers render contiguous ranges, so builds are rare.

## Pitfalls hit
- three r187 removed PCFSoftShadowMap (we use PCFShadowMap). Physical light units: candela, decay 2.
- `char.place(x, z, yaw, y)` — z is the 2nd arg, y last.
- `Euler` order for shoulders is ZXY; twist < 0 bends the forearm inward (hands meet in front).
- Shot build runs with `ctx.t` already set, but **don't** make built geometry depend on t.
- Lanterns parented to hands inherit character scale (kids 0.8) — use `size: 1.3` for readable lanterns.
- Leaves/emissive under strong point lights go pastel/white: keep `color` dark and drive look with emissive.
