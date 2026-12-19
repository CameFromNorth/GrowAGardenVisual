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
- `src/kit/env_square.js` Eldermoor square. `src/kit/post.js` DOF (autofocus)/bloom/tone map/grade.
- `src/kit/materials.js` PBR material library + env reflections. `src/kit/weather.js` snow, breath, haze cones, mist, smoke.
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
- **No empty bottom thirds.** Characters should fill roughly 30–75 % of frame height (feet/props near 70–80 %),
  faces above the caption band. If the ground fills the lower third, go tighter (vfov 30–40° from further back),
  lower the camera, or put foreground elements (crowd shoulders, props, dais edge) there.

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
Runtime-added expressions (defined outside faces.js, available once that module is imported):
`x_whisperO, x_whisperS, x_closedSad` (src/kit/x_lake_elin.js); `whisper, whisperShut, hopeful, hopefulO, nervous,
disbelief, hurt, welling, sneer` (src/kit/x_ceremony_common.js); `priestSpeak, priestSpeak2` (src/shots/s13.js — only after s13
is built in that worker; import its definition rather than relying on it elsewhere). Add your own with
`registerExpression(name, def)` from faces.js (faces.js never resets EXPRESSIONS).
Poses (pure; return pose objects): `Poses.idle(t,{seed,amp})`, `walk(t,{speed,amp})`, `run`, `raiseArms(t,{which,amount})`,
`holdLantern(t,{hand,height:'low'|'chest'|'high'|'both'|'bothHigh'})`, `point(t,{hand,raise,spread})`, `laugh`, `cheer`,
`bow(t,{amount})`, `kneel(t,{amount})`, `tremble(t,{amp})` (additive), `fall(t)`, `clutch(t)`, `slump(t,{amount})`.
Combine: `Poses.over(base, layer, w)` (replace limbs present in layer), `Poses.mix(a,b,w)`, `Poses.add(a,b,w)`.
Raw pose keys: bodyX/Y/Z, bodyRX/RY/RZ, spineX/Y/Z (X+ = lean forward), headX/Y/Z (X+ = nod down, Y+ = turn to own
left), armL/armR = [raise fwd, spread out, twist (− = elbow bends inward), elbow], legL/legR = [swing fwd, spread, knee],
kneel 0..1, skirt, grip 0..1 (fists), reach 0..1 (extra shoulder lift + ~55 % longer arms for clear overhead reaches;
`holdLantern 'bothHigh'` uses reach 1: hands meet ~0.35 head-heights above the head, face clear front & 3/4),
cloak/mantle cloth (6/4 hinged panels): `cape` (rad, total swing-back spread along the length), `capeCurl` (extra bend toward
the hem), `capeFlutter` (wave amplitude, rad) + `capePhase` (shot-supplied phase, e.g. t*12), `capeUp` 0..1 (streams upward
when falling). `Poses.run/walk` set flutter, `Poses.fall` sets capeUp. Panels: `char.acc.capeSegs`. shoulderUp 0..1 (lifts/widens the shoulder pivot for overhead reaches), armStretch (0..0.2,
lengthens the arm). Shoulder Euler order is XZY: `spread` is always outward (+) / inward (−) whatever the raise.
`raiseArms`, `holdLantern 'high'|'bothHigh'` and `cheer` already set shoulderUp/armStretch so the face stays clear. Test sheets: `--test test_poses` (`--tl 1` for page 2), `--test test_pose1 --tl N` (one pose, big),
`--test test_lantern` (lit-lantern close-up in the square), `--test test_cast`, `--test test_faces`.

## Props (`kit/props.js`)
`makeLantern({light, size, range, power, seed})` → `{group, setGlow(v 0..1+, t)}`; origin = hang ring.
**Gripping props:** `gripProp(ch, prop, {hands, mode, lift, slide, yaw, dir})` (character.js, re-exported by props.js),
call every frame after `setPose`; add `grip: 1` to the pose for fist-shaped hands.
```js
broom = makeBroom(); scene.add(broom);
elin.setPose(Poses.over(Poses.idle(t), { armL: [0.9, -0.1, -1.2, 1.2], armR: [0.55, -0.2, -1.2, 1.5], grip: 1 }));
gripProp(elin, broom, { hands: 'both', mode: 'shaft' });           // shaft (+Y) runs through both fists
```
Modes: 'shaft' (+Y along the line between the hands, or `dir` world vector for one hand; `slide` moves along it),
'aloft' (upright, origin `lift` m above the hands — lantern held over the head: `{hands:'both', mode:'aloft', lift: 0.62}`
with a size-1.3 lantern on a kid), 'hang' (upright, origin at the hands).
Lantern point lights use decay 1 and intensity `0.5·min(power,2)·glow·size` so a held lantern never clips the
holder's face/clothes, while the glass/flame stays bright (bloom). Attach: `char.hand('R').add(l.group)` then every frame `keepUpright(l.group, swingX, swingZ)` (use `pendulum(t, amp, freq, seed)`)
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
treeLanterns, leavesPerCluster, detail, snow, snowfall, market, cobbles, fairyLights, envIntensity })` — sets fog, background,
sky, lights. Per frame: `sq.update(t)`.
**Winter-festival set (default on):** modelled timber-frame houses (protruding beams, framed windows with mullions, sills,
shutters, glassWarm panes with interior silhouettes, plank doors with iron straps, jettied floors, shingle eaves, snow-blanketed
roofs with lips + icicles, dormers, chimneys with smoke); ~15k individual instanced cobbles (r 7.7–26, concentric rings, with snow gathered in the gaps,
by coverage); a ground snow sheet (alpha-masked, 0.4 cm, *below* the stone tops — feet never sink); drifts at the
walls; 4 market stalls (`sq.stalls`, at r≈27.6, angles −0.75, 0.9, −1.62, −2.35 rad) with wares, garlands and fairy lights;
barrels, crates, sacks, 4 benches (r 24.2), a lit fence beside the east stall, a roofed well at (16.9, 0, 4.5); ~3000 fairy-light
bulbs (house-to-house, lamp-to-house, tree spokes, dais rim + lower step, a spiral up the trunk, stall eaves/counters);
snow on boughs, roots, dais rim, lamps, temple ledges, keep crenellations/balcony; haze cones under lamps; falling snow,
chimney smoke and low mist; fireflies are subtler. Materials come from `materials.js` (via `x_square_mats.js`, which falls
back to local canvas materials) and `applyEnv` is applied to the scene.
Options: `detail:false` → the old simple houses/flat ground (fast); `snow:false` → no ground/roof/bough snow, no snowfall;
`snowfall:false` → keep settled snow but no falling flakes; `market:false` → no stalls/props/well; `cobbles:false`;
`fairyLights:false`; `envIntensity` (0.3).
New handles: `sq.stalls[i].{group,front}`, `sq.obstacles` (keep-out circles {x,z,r} — `populateCrowd` now avoids them unless
`avoidProps:false`), `sq.kit` (InstancedMeshes by part name, e.g. `sq.kit.snow`, `sq.kit.icicle`), `sq.cobbles.meshes` (4 irregular stone shapes; `.mesh` = first),
`sq.groundSnow`, `sq.fairy.{bulbs,glow,wires,positions}`, `sq.weather.{snowNear,snowFar,smoke,mist}` (snow/smoke are also
in `sq.fx`, so `sq.fx.forEach(f => f.opacity = 0)` hides them too), `sq.coverage(x,z)` → ground snow 0..1, `sq.hazes`.
Budget: a square shot now costs ~2 s/frame single page, ~0.5–0.7 s/frame wall with 4 workers (first frame ~8 s to build).
Keep cameras ≥ 0.5 m from bulb strings (the closest ones become large bokeh balls) and don't place cameras inside r 26–29
in the stall sectors.
Lighting intent: warm amber (tree gold + lanterns + windows) vs deep blue-violet night (moon, hemi, fog); teal only as an
accent on the leaves (`treeTeal` is weak; `treeGold` is the main tree light, high under the canopy). `lights.fill` is a soft
warm south directional (no shadows) so crowds read from the camera side.
Handles: `daisTop, daisRadius, trunkRadius, balcony{position,yaw}, temple{door,steps,rose}, lights{hemi,moon,treeTeal,treeGold,
warmL,warmR,templeL,fill}, tree, houses, lamps, setTreeGlow(v), setLanternSwing(v)` (1 breeze, 4+ trembling ground),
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
- Limb stretch (armStretch/reach) scales the meshes along the limb and moves the pivots — never scale a parent group
  non-uniformly (it skews elbow angles).
- Beards start below the mouth (moustache halves + jaw + chin/split beard) so priest/king expressions read.
- Shoulder Euler order is XZY (was ZXY in the first version, where spread flipped sign for raised arms); twist < 0 bends
  the forearm inward (hands meet in front, see `holdLantern 'both'` and `clutch`).
- Shot build runs with `ctx.t` already set, but **don't** make built geometry depend on t.
- Lanterns parented to hands inherit character scale (kids 0.8) — use `size: 1.3` for readable lanterns.
- Leaves/emissive under strong point lights go pastel/white: keep `color` dark and drive look with emissive.

## Street & Lake (`kit/env_street.js`, `kit/env_lake.js`; helpers `kit/x_lake_*.js`)
- **Street** `const st = buildStreet(ctx, { scene, shadowCenter, shadowRadius, snow=true, snowCount })`; per frame `st.update(t)`.
  Street runs along Z: town (warm, lit) toward +Z, gate inner face at `STREET.gateZ` (−46), arch 4.6×6 m at x=0,
  street half-width 4.3. Moon low ahead in the north (`STREET.moonDir`). Elin's running line `STREET.pathX(z)`;
  `st.setFootprintsBehind(z)` shows prints with z > given z (she runs toward −Z). `st.setWarmth(k)` scales lamp
  lights; `st.setShadowFocus(c, r)`. Handles: `lights{hemi, moon, lamps[], torchL, torchR}`, `torchPos`, `lampPos`,
  `scene.fog` (FogExp2, density 0.011 — shots may raise it). 7 point lights total.
- **Lake** `const lk = buildLake(ctx, { scene, shadowCenter, shadowRadius, aurora, fog, dust })`; per frame
  `lk.update(t)` (call setters before it). Elin's kneel spot K = origin on the ice (y=0); south shore at
  `LAKE.shoreZ` (+41), lake ~340 m long to the north; moon NNW (`LAKE.moonDir`, visible in north-facing wides);
  aurora across the northern sky (pure function of t, also reflected by the ice); town lights far SE
  (`LAKE.townPos`). Ice effects: `lk.setGlow(v)` under-ice gold/blue light at K (+2 small lights under the ice),
  `lk.setCracks(p 0..1)` branching glowing fractures racing out from K (90 m texture), `lk.setHole(r)` cut-out.
  `lk.walkPath(z)`, `lk.setWalkPrintsBehind(z)` / `setWalkPrints(n)` footprint trail shore→K.
  `terrainHeight(x,z)` for placing things on the shore. Physical light units: glow lights are ~2 cd — anything
  ≥5 cd near Elin overexposes; emissive crack/glow terms are already tuned for bloomThreshold ≈0.8–1.0.
- `x_lake_common.js`: `makeNightSky({moonDir, aurora, milky, stars})` (shared sky GLSL `SKY_GLSL`), `makeMountains`,
  `makePines(items)` (instanced blocky pines), `makeFootprints`, `stepsAlong`.
  **Look v2:** street = modelled houses from `x_square_set` (`buildHouseDetailed`), wet `mat.cobble` under a vertex-alpha
  snow sheet (deep at walls, trodden lane, cart ruts), fairy-light strings thinning toward the gate, iron-banded gate doors,
  haze cones on lamps/torches, chimney smoke, mist beyond the gate, `weather.snowfall`; lake = `mat.snow` shore + drifts,
  snow-capped rocks, ice micro-normal, `applyEnv`, ground mist + sparse snowfall. Both envs: call
  `st.updateWeather(t, camera)` / `lk.updateWeather(t, camera, air)` AFTER aimAt every frame (air 0 hides snow+mist).
  `x_lake_elin.js`: `kneelOverLantern(t, bow)`, `makeBreath(scene)`, extra expressions `x_whisperO`, `x_whisperS`,
  `x_closedSad` (closed eyes). `x_lake_shatter.js`: `makeShatter(lk, {R})` → shards/chips/flash/dark shaft;
  `update(s, t, {light})` with s = seconds since the split; `fallY(s)` Elin's slow-motion drop.

## Cavern & Dragon (`kit/env_cavern.js`, `kit/dragon.js`, helpers `kit/x_cavern_util.js`)
`const cav = buildCavern(ctx, { scene, heroChain, chains, crystals, pillars, stalactites, debris, shaft, dust, dragonZone,
hub, extraPillars:[[x,z,r]], crystalExclude:[{x,z,r}] (also clears stalagmites), crystalLights (≤4), shaftRay, fog })`.
Landing spot = origin (snow/ice/rubble under a cold shaft from y≈160); the dragon zone (flat floor) is around (0,−45).
`cav.groundY(x,z)`, `cav.hero` (hero chain: `curve`, `transforms`, `touchLink` = vertical link nearest the origin, `dims`),
`cav.lights {hemi, rim, front, shaft, crystal[]}`. Air (shaft flakes, ground mist) needs the camera: call
`cav.updateAir(t, camera)` AFTER the camera is placed (the cavern shots wrap update() to do it). Materials: env-mapped wet
floor (glossier near the landing patch), strata'd pillars, clustered stalactites, instanced floor slabs/rubble
(`crystalExclude` zones also keep slabs/stalagmites out of camera paths), crystal rock sockets, `mat.snow` cone + `mat.ice`. Per frame `cav.update(t, { ambient, crystal, shaft, dust, runeGlow,
wave:{t0, speed, origin, from} })` (`ambient` scales hemi/rim/front fill) — `wave` ignites crystals outward from `origin` at `speed` m/s.
Chains: `chainTransforms(curve,{scale})` + `buildChainMeshes(lists, chainMaterials(), {scale, runeEvery})`; scale 1 link
= 8.5 m long, 5.3 m wide; even link indices stand vertical.

`const dr = makeDragon(ctx, { body, chains, eyeLight, lightPower })` → head + neck + coils, both eyes, muzzle/neck chain
loops, two dynamic muzzle tethers (`dr.setTetherAnchors([v1, v2])`). Local frame: jaw line y=0 (put group at y≈6.3 so it
rests on the floor), snout +Z (tip z≈40), eyes at (±7.9, 5.4, 13), eyeball R 4.2 (opening ≈ 8 m × 5 m).
`dr.update(t, { eyeOpen 0..1, pupil 0..1 (0 = razor slit), look: Vector3, headLower 0..1, headLift (m), headPitch, headYaw, runeGlow,
scaleGlow (gold scale-edge emissive), glow (iris), eyeLight, blink, saccade, breath, mistT (s since exhale), mist })`.
Helpers: `eyeWorld()`, `eyeDirWorld()`, `eyeFrontWorld()`, `snoutWorld()`, `nostrilWorld()`. The main (+X) eye owns a gold
SpotLight pointing along its gaze (lights what it looks at, not its own face). `placeDragonEye(dr, eyePos, gazeYaw)` in
`shots/s20.js` puts the eye at a world point facing a yaw. Test rig: `--test test_dragon --tl 0..6`.

## Beasts v2 (`kit/beasts.js`)
All three keep the v1 signature `makeX({scale, light, seed}) → { group, rig, update(t, state), height, anchors.head }`
(origin at the feet, facing +Z). `update` is a pure function of `(t, state)`; omitted state = calm idle (breathing,
blinking flames, head glances). Each beast owns ≤ 1 PointLight (decay 1 — no near-field blowout; pass `light:false`
for extras). `rig` is the animated root (scaled by appear/assemble) — parent nothing to it.
- **Fire fox** (~1.05 m × scale): legs are 2-bone IK (paws stay planted). state: `appear 0..1` (flame-swirl
  materialize: additive flame streaks spiral in, body pops in at 0.42–0.82 with a white-hot flash; move `group` along
  an arc meanwhile for a "comet"), `walk 0..1` + `phase` (gait cycles — drive from distance/0.6–0.95 m for no foot
  slide; default `t*speed`), `sit 0..1`, `bow 0..1` (play-bow: chest down, forelegs forward, head low, ears back),
  `look:[yaw,pitch]`, `wag 0..1`, `ears 0..1` (flatten), `glow`.
- **Storm hawk** (~0.9 m perched, span ~2.5 m): `spread 0..1` (0 folded along the flanks, ~0.5 mantled/half-open
  — the "landed on an arm" pose, 1 fully open), `fly 0..1` (body horizontal, legs tucked), `flap 0..1` + `flapRate`,
  `dive 0..1` (wings swept back, nose down), `pitch` (extra, + = nose down; use path slope), `talons 0..1` (legs reach
  forward, toes open — landing), `bow 0..1` (head dips, wings droop, tail fans), `tailFan`, `lightning 0..1+` (arcs
  crawling along the wings), `look`, `appear`, `glow`. Head is stabilised against body pitch. Perch: put `group` at a
  hand-grip world position (`char.hand('L')` + child Object3D), set yaw explicitly.
- **Stone bear** (2.6 m × scale; use scale ≈1.25 next to smallBoy): `assemble 0..1` (blocks rise from under the
  cobbles low-to-high, spin and lock in with overshoot; cobble debris swirls up; runes/eyes ignite in the last 25 %),
  `sinceAssembled` (s, optional: rune flash on completion), `headDown 0..1`, `bow 0..1` (front legs fold, head to the
  ground), `look`, `tilt` (head roll), `breathe`, `walk`/`phase`, `glow`.
- Test sheet: `npm run still -- --test test_beasts --dur N` (N = 10 fox / 11 hawk / 12 bear state grids,
  13 fox close-up, 14 hawk perched, 15 hawk spread, 16 bear + boy).

## Materials (`kit/materials.js`)
Procedural PBR set: tileable albedo + **normal** + roughness maps (512², cloth 256²), generated once per worker page
and cached; `mat.<kind>(opts)` returns a **cached** `MeshStandardMaterial` (same opts ⇒ same instance — never mutate it;
`mat.unique(kind, opts)` for animated copies). Albedo maps are near-neutral detail × `color`, so every colour shares one set.
```js
import { mat, applyEnv, worldUV } from '../kit/materials.js';
wall.material = mat.planks({ color: '#8f6a48', repeat: [3, 2] });       // or worldUV(geo, 1.0): 1 UV unit = 1 m
ground.material = mat.cobble({ wet: true });  applyEnv(scene, { intensity: 0.3 });
```
Kinds: `planks` (5 vertical boards/tile, gaps, end seams, knots), `timber`, `wood`, `plaster`, `stone` (ashlar, 4 rows),
`cobble` (≈8×8 setts), `roof` (8 rows of staggered shingles; v=1 is the ridge), `bark`, `snow` (sparkle + cool emissive lift),
`ice`, `iron`, `gold`, `cloth` (plain weave), `paper` (`pattern:'plain'|'stripes'|'dots'`, `color2`; colours baked),
`glassWarm` (lit pane: emissive gradient over the face's 0..1 UV, `intensity`), `glass` (transparent, `opacity`).
opts: `color, repeat:[u,v], rough, wet (darker + glossy + reflections), seed (variant), emissive, emissiveIntensity, bump
(normal strength ×), metal, env:false (no built-in reflections)`. Tile ≈ 1 m (cobble 1.2 m ≈ 8 setts, iron/gold 0.25 m, cloth 5 cm).
`worldUV(geometry, metresPerTile)` rewrites a geometry's UVs as box-projected world-scale coords (do it on your own geometry,
not on shared `rbox()` caches). `mat.textures(kind, {seed, repeat})` → raw `{map, normalMap, roughnessMap}` for custom materials.
`applyEnv(scene, {intensity=0.35})` sets a procedural night-sky / warm-horizon PMREM as `scene.environment` (lights diffuse a
little too — keep ≤ 0.4). `iron/gold/ice/glass/wet` materials carry that env map themselves even without `applyEnv`.
Characters: clothes keep their painted albedo and gain the `cloth` micro-normal (`clothify` in character.js); hair is a bit
glossier; crowns/circlets/mitre trim `gold`; clasp, lantern frames `iron`; lantern glass has a soft inner gradient; broom /
staff / torch shafts `wood`. Test board: `npm run still -- --test test_mats` (`--tl 1` close-up at ~3 m).
Don'ts: no `repeat` < 1 on big surfaces with knotty kinds (planks/timber) — knots get huge; don't put `wet` on vertical walls;
use `seed` to break repetition between neighbouring buildings.

## Depth of field & glow (`kit/post.js`)
Chain: scene (MSAA, HDR, depth texture) → **DOF** (half-res, CoC-weighted 28-tap Vogel gather with near/far separation, tile
max + dilation so blurred foreground spills over sharp background, bright-point bokeh weighting, 3×3 post-filter, full-res
composite) → bloom → ACES → grade. Thin-lens CoC from the camera's vfov on a 24 mm-high "sensor".
**Autofocus:** `aimAt(cam, pos, subject)` stores the subject's view depth in `cam.userData.focus` (cleared every frame by
main.js); post focuses there. No aimAt and no `dof.focus` ⇒ DOF off. `focusOn(cam, worldPoint)` (core.js) re-targets
autofocus without moving the camera (call after aimAt).
```js
post: { dof: { aperture: 1.6 } }                  // stronger blur for this shot (static)
update(t, dur, ctx) { ...; ctx.post.dof.focus = lerp(1.2, 3.4, k); }     // rack focus (metres)
post: { dof: false }                               // off (ctx.post.dof = false in update also works)
```
`ctx.post.dof` fields: `focus` (m), `aperture` (blur ×, default 1 ≈ f/1.6), `fstop` (overrides aperture), `maxBlur` (26 px
@1080p), `near` (true: blur foreground), `range` (0.25: ± fraction of the focus distance kept perfectly sharp), `deadZone`
(1 px), `bokeh` (0.6). At default: subject at 3 m (vfov 44°) → background at ∞ ≈ 15 px blur radius, 1.5 m foreground ≈ 12 px;
close-ups (1–1.5 m) blur the background strongly; wides (focus ≥ 12 m) stay essentially sharp.
Additive/transparent sprites don't write depth, so screen DOF blurs them with whatever is behind; `weather.js` sprites (and
anything using its pattern) size themselves into bokeh discs from the same focus/CoC instead.
**Bloom** now uses a local-contrast bright pass: a pixel blooms only if it is brighter than `bloomThreshold` AND
`bloomLocal` (1.25) × its neighbourhood mean — unless it exceeds `bloomHot` (1.8). So bulbs, flames, eyes, sparks glow, but
big lit faces / snow / plaster / large windows don't wash out. `bloomWarmth` (1) tints the wide halo slightly amber.
Set `bloomLocal: 0` for the old behaviour. Debug: `window.__dbg = { noDof: true }`, `window.postStats()` → `{focus, k, dof}`.
Test: `--test test_dof` (`--tl 0` autofocus, `1` rack to the fence, `2` DOF off).
Don'ts: don't aim the camera at a point far behind the subject (focus follows the aim point); for over-the-shoulder shots
aimed past a foreground character, set `dof.focus`; don't push `aperture` > 2.5 in wides (miniature look).

## Weather (`kit/weather.js`) — "now you can see the air"
Stateless (pure in `t` + camera), depth-tested, no depth writes, ≤ ~1.0 HDR (bloom-safe). Add `.object` to the scene.
```js
const snow = snowfall(ctx, { density: 1, wind: [0.3, 0.05], nearFlakes: 16 }); scene.add(snow.object);
const br = breath(ctx, { rate: 0.3 }); scene.add(br.object);           // per frame: br.update(t, elin)
const haze = hazeCone(ctx, { length: 3.2, radius: 1.4 }); haze.object.position.copy(bulbPos); scene.add(haze.object);
// update(t): snow.update(t, camera) AFTER aimAt; haze.update(t); haze.set(glow)
```
- `snowfall(ctx, {volume, center, density, wind, size, speed, nearFlakes, color, opacity, ahead, seed})` — two flake layers
  wrapping in a box that follows the camera (or pinned with `center`) + sparse near-lens flakes that become bokeh discs.
  `snow.opacity = v` fades it.
- `breath(ctx, {rate, size, opacity, strength, seed})` → `update(t, character | mouthVec3, forward?)`: puffs on a fixed
  schedule from just in front of the mouth, drift/expand/fade (~2 s). Cold exteriors only.
- `hazeCone(ctx, {color, length, radius, topRadius, opacity, halo, dir})` → `{object, set(v), update(t)}` lit air under a
  lamp + soft halo (additive, capped at 0.35).
- `groundMist(ctx, {center, size:[w,d], height, count, color, opacity, drift})` → `update(t, camera)`: low drifting sheets.
- `chimneySmoke(ctx, {origin, height, rate, count, wind, size, color, opacity})` → `update(t)`.
- `dustMotes(ctx, {center, box, count, color, size})` → `update(t)` (fx.js dust with gentle defaults).
Test: `--test test_weather` (`--tl 0..1` close-up with breath, `--tl 2` wide with lamp haze, smoke, mist).
Don'ts: don't parent `breath`/`snowfall` objects to characters or the camera (they're world-space); keep mist opacity ≤ 0.25
in front of faces; snowfall in interiors reads as a bug.
