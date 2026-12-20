// Cast presets: our own pixel skins (painted in code) for the AI characters and the two human players.
//   makeCast(name, overrides) -> block character (see blockchar.js)
//   CAST names: chatgpt, claude, gemini, grok, deepseek, playerA, playerB
// Rim colours / screen images per character are defaults; shots can change them (setRim, setScreen).
import { makeBlockChar } from './blockchar.js';
import { shadeC } from './pixel.js';

// ------------------------------------------------------------------ paint helpers (skin pixels, face-local coords)
/** base clothing: suit jacket on body/arms, pants + shoes on legs */
function paintBase(sk, { top, arms = top, pants, shoes = shadeC(pants, 0.6), amt = 0.05 }) {
  sk.fill('body', 'all', top, { amt });
  for (const s of ['L', 'R']) { sk.fill('arm' + s, 'all', arms, { amt }); sk.fill('leg' + s, 'all', pants, { amt }); sk.band('leg' + s, 10.5, 1.5, shoes); sk.fill('leg' + s, 'bottom', shoes); }
}
/** suit front: shirt V, collar points, tie, lapels, buttons. tieGlow: paint the tie emissive */
function paintSuitFront(sk, { jacket, shirt = '#d9dedc', tie, tieGlow = false, collar = shirt, vDepth = 5, tieLen = 9, tieW = 2 }) {
  const lap = shadeC(jacket, 0.62), lapHi = shadeC(jacket, 1.25);
  // shirt V
  for (let y = 0; y < vDepth; y++) {
    const half = 2.0 - y * (1.6 / vDepth);
    sk.rect('body', 'front', 4 - half, y, half * 2, 1, shirt, { amt: 0.03, step: 0.5 });
    sk.px('body', 'front', 4 - half - 0.5, y, lap, 0.5, 1); sk.px('body', 'front', 4 + half, y, lap, 0.5, 1); // lapel edge
    sk.px('body', 'front', 4 - half - 1, y, lapHi, 0.5, 1);
  }
  // collar points
  sk.px('body', 'front', 2.0, 0, collar, 1.5, 1); sk.px('body', 'front', 4.5, 0, collar, 1.5, 1);
  sk.px('body', 'front', 2.5, 1, collar, 1, 0.5); sk.px('body', 'front', 4.5, 1, collar, 1, 0.5);
  // tie: knot, then widening blade, pointed tip
  if (tie) {
    const T = (x, y, w, h) => (tieGlow ? sk.glow('body', 'front', x, y, w, h, tie) : sk.px('body', 'front', x, y, tie, w, h));
    T(3.5, 0, 1, 1);
    for (let y = 1; y < tieLen - 1; y++) { const w = Math.min(tieW, 1 + y * 0.25); T(4 - w / 2, y, w, 1); }
    T(3.5, tieLen - 1, 1, 0.75);
    if (!tieGlow) { sk.px('body', 'front', 3.5, 0, shadeC(tie, 0.75), 1, 0.5); }
    else { sk.px('body', 'front', 3.5, 0.5, shadeC(tie, 0.8), 1, 0.25); }
  }
  // buttons
  sk.px('body', 'front', 2.5, 7, shadeC(jacket, 0.5), 0.5, 0.5); sk.px('body', 'front', 2.5, 9, shadeC(jacket, 0.5), 0.5, 0.5);
  // jacket hem shadow
  sk.rect('body', 'front', 0, 11.5, 8, 0.5, shadeC(jacket, 0.7));
  sk.rect('body', 'back', 3.75, 6, 0.5, 6, shadeC(jacket, 0.75)); // back seam / vent
}
/** sleeve cuff band (shirt) + hand colour at the arm ends */
function paintCuffs(sk, { cuff = '#d9dedc', hand, cuffY = 9.5, cuffH = 1 }) {
  for (const s of ['L', 'R']) {
    sk.band('arm' + s, cuffY, cuffH, cuff, { amt: 0.03, step: 0.5 });
    if (hand) { sk.band('arm' + s, cuffY + cuffH, 12 - cuffY - cuffH, hand); sk.fill('arm' + s, 'bottom', hand); }
    else sk.fill('arm' + s, 'bottom', shadeC(cuff, 0.9));
  }
}
/** human head: skin, hair (top/back/sides), eyes, brows, mouth; style options */
function paintHumanHead(sk, o) {
  const { skin, hair, iris, brow = shadeC(o.hair, 0.8), mouth = 'line', beard, fringe = 'side', seed = 1 } = o;
  sk.fill('head', 'all', skin, { amt: 0.05 });
  sk.fill('head', 'top', hair, { amt: 0.09 });
  sk.fill('head', 'back', hair, { amt: 0.09 });
  sk.rect('head', 'back', 0, 6.5, 8, 1.5, skin);
  for (const f of ['left', 'right']) { sk.rect(f === 'left' ? 'head' : 'head', f, 0, 0, 8, 2, hair, { amt: 0.09 }); }
  // side burns / back hair on sides
  sk.rect('head', 'left', 5, 2, 3, 3, hair, { amt: 0.09 }); sk.rect('head', 'right', 0, 2, 3, 3, hair, { amt: 0.09 });
  sk.rect('head', 'left', 3, 3.5, 1, 1.5, shadeC(skin, 0.85)); sk.rect('head', 'right', 4, 3.5, 1, 1.5, shadeC(skin, 0.85)); // ears
  // fringe
  sk.rect('head', 'front', 0, 0, 8, 1.5, hair, { amt: 0.09 });
  if (fringe === 'side') { sk.rect('head', 'front', 0, 1.5, 3, 0.75, hair, { amt: 0.09 }); sk.rect('head', 'front', 0, 1.5, 1, 1.5, hair); sk.rect('head', 'front', 7, 1.5, 1, 1, hair); }
  else if (fringe === 'flat') { sk.rect('head', 'front', 0, 1.5, 8, 0.5, hair); sk.rect('head', 'front', 0, 2, 1, 1, hair); sk.rect('head', 'front', 7, 2, 1, 1, hair); }
  else if (fringe === 'spiky') { for (let x = 0; x < 8; x += 2) sk.rect('head', 'front', x, 1.5, 1, 0.75, hair); }
  // brows
  sk.px('head', 'front', 1, 3, brow, 2, 0.5); sk.px('head', 'front', 5, 3, brow, 2, 0.5);
  // eyes: white + iris (iris toward the nose)
  sk.px('head', 'front', 1, 4, '#f4f4f2', 2, 1); sk.px('head', 'front', 5, 4, '#f4f4f2', 2, 1);
  sk.px('head', 'front', 2, 4, iris, 1, 1); sk.px('head', 'front', 5, 4, iris, 1, 1);
  sk.px('head', 'front', 2, 4, shadeC(iris, 1.35), 0.5, 0.5); sk.px('head', 'front', 5, 4, shadeC(iris, 1.35), 0.5, 0.5);
  // nose shade
  sk.px('head', 'front', 3.5, 5, shadeC(skin, 0.82), 1, 0.75);
  if (beard) {
    sk.rect('head', 'front', 0.5, 5.5, 7, 2.5, beard, { amt: 0.1 });
    sk.rect('head', 'front', 0, 4.5, 0.75, 3.5, beard, { amt: 0.1 }); sk.rect('head', 'front', 7.25, 4.5, 0.75, 3.5, beard, { amt: 0.1 });
    sk.rect('head', 'bottom', 0, 0, 8, 8, beard, { amt: 0.1 });
    sk.rect('head', 'left', 0, 5, 3, 3, beard, { amt: 0.1 }); sk.rect('head', 'right', 5, 5, 3, 3, beard, { amt: 0.1 });
  }
  if (mouth === 'grin') {
    sk.px('head', 'front', 2, 6, shadeC(skin, 0.55), 4, 1.25); sk.px('head', 'front', 2.25, 6.25, '#f7f5ee', 3.5, 0.75);
  } else if (mouth === 'smirk') {
    sk.px('head', 'front', 2.5, 6.5, shadeC(skin, 0.55), 3, 0.5); sk.px('head', 'front', 5.5, 6.25, shadeC(skin, 0.55), 0.5, 0.5);
  } else {
    sk.px('head', 'front', 2.5, 6.5, beard ? shadeC(beard, 0.6) : shadeC(skin, 0.6), 3, 0.5);
  }
}

// ------------------------------------------------------------------ presets
export const CAST = {
  chatgpt: {
    name: 'chatgpt', seed: 11,
    head: { type: 'monitor', size: [8, 8, 8], casing: '#262b31', bezel: 0.7, recess: 0.5, screen: 'gpt', glow: 1.1 },
    rim: { color: '#46ffa0', strength: 0.9, width: 1.3 },
    paint(sk) {
      const jacket = '#232628'; // charcoal (green comes from the rim, not the cloth)
      paintBase(sk, { top: jacket, pants: '#1b1d1f', shoes: '#0f1112' });
      paintSuitFront(sk, { jacket, shirt: '#d7dcda', tie: '#4fe597', tieGlow: true, tieLen: 9, tieW: 1.6 });
      paintCuffs(sk, { cuff: '#c3ccc8', cuffY: 10, cuffH: 1.25 });
    },
    glow: 0.3,
  },
  deepseek: {
    name: 'deepseek', seed: 23,
    head: { type: 'monitor', size: [8, 8, 8], casing: '#737b95', bezel: 1.25, recess: 0.5, screen: 'ds_eyes', glow: 1.1 }, // reference look; 'whale' also available
    rim: { color: '#5d8cff', strength: 1.0, width: 1.3 },
    paint(sk) {
      const jacket = '#2a52b8';
      paintBase(sk, { top: jacket, arms: '#dfe3ea', pants: '#1c2a5a', shoes: '#0d1122' }); // white shirt sleeves, blue vest/jacket body
      paintSuitFront(sk, { jacket, shirt: '#eef1f6', tie: '#1d3f9e', tieGlow: false, tieLen: 8, vDepth: 6 });
      paintCuffs(sk, { cuff: '#cdd6ea', cuffY: 10, cuffH: 1.25 });
    },
    glow: 0.5,
  },
  claude: {
    name: 'claude', seed: 31,
    outer: { head: true },
    rim: { color: '#ffd27a', strength: 0.55, width: 1.1 },
    extras: [{ part: 'head', size: [8.6, 0.7, 3.2], at: [0, 1.35, 5.2], color: '#2c2d31', amt: 0.05 }], // cap brim
    paint(sk) {
      const hoodie = '#f1a22c', hood2 = '#d98a1c', face = '#c9c8cf';
      paintBase(sk, { top: hoodie, pants: '#3a332e', shoes: '#1d1a18', amt: 0.04 });
      // hoodie details: neck opening, drawstrings, pocket, ribbed hem & cuffs
      sk.rect('body', 'front', 2.5, 0, 3, 1, shadeC(hoodie, 0.55));
      sk.px('body', 'front', 2.75, 1, '#1a1a1c', 0.5, 5); sk.px('body', 'front', 4.75, 1, '#1a1a1c', 0.5, 5.5);
      sk.px('body', 'front', 2.75, 6, '#2a2a2c', 0.5, 0.5); sk.px('body', 'front', 4.75, 6.5, '#2a2a2c', 0.5, 0.5);
      sk.rect('body', 'front', 1.5, 7.5, 5, 2.5, hood2); sk.rect('body', 'front', 1.5, 7.5, 5, 0.4, shadeC(hoodie, 0.7));
      sk.band('body', 11, 1, hood2);
      sk.rect('body', 'back', 1, 0, 6, 3, hood2); sk.rect('body', 'back', 1.5, 3, 5, 1, shadeC(hood2, 0.9)); // hood folded on the back
      for (const s of ['L', 'R']) { sk.band('arm' + s, 10, 0.75, hood2); sk.band('arm' + s, 10.75, 1.25, face); sk.fill('arm' + s, 'bottom', face); }
      // head: grey robot face, dark visor with amber glowing eyes
      sk.fill('head', 'all', face, { amt: 0.04 });
      sk.rect('head', 'front', 1, 3, 6, 3.5, '#17161b', { amt: 0.04 });
      sk.glow('head', 'front', 1.75, 3.6, 1.5, 2.4, '#ffb02e'); sk.glow('head', 'front', 4.75, 3.6, 1.5, 2.4, '#ffb02e');
      sk.px('head', 'front', 1, 6.5, shadeC(face, 0.85), 6, 0.5);
      // cap (outer layer): crown on top + band all round rows 0..3
      const cap = '#2c2d31';
      sk.fill('headO', 'top', cap, { amt: 0.05 });
      for (const f of ['front', 'back', 'left', 'right']) sk.rect('headO', f, 0, 0, 8, f === 'front' ? 2.6 : 3, cap, { amt: 0.05 });
      sk.rect('headO', 'front', 0, 2.2, 8, 0.4, '#3c3d43');
    },
    glow: 0.9,
  },
  gemini: {
    name: 'gemini', seed: 41,
    head: { type: 'monitor', size: [9.5, 8.5, 8], casing: '#b2aebb', bezel: 1.4, recess: 0.8, screen: 'rainbow', glow: 1.25, crt: { size: [7, 6, 3], color: '#9a96a4', drop: 0.4 }, lift: 0.2 },
    rim: { color: '#c6b4ff', strength: 0.9, width: 1.3 },
    paint(sk) {
      const suit = '#8a869a', dark = '#5d5970';
      paintBase(sk, { top: suit, pants: '#6c687d', shoes: '#3b3847' });
      // utility straps / panel lines
      sk.rect('body', 'front', 1.5, 0, 1, 12, dark); sk.rect('body', 'front', 5.5, 0, 1, 12, dark);
      sk.rect('body', 'front', 2.5, 0, 3, 1.5, shadeC(suit, 1.15));
      sk.rect('body', 'front', 0, 8, 8, 1, dark);
      sk.px('body', 'front', 3.5, 4, '#e6dcff', 1, 1);
      for (const s of ['L', 'R']) { sk.band('arm' + s, 9.5, 1, dark); sk.band('arm' + s, 10.5, 1.5, '#9e9ab0'); sk.fill('arm' + s, 'bottom', '#9e9ab0'); }
    },
  },
  grok: {
    name: 'grok', seed: 53,
    rim: false,
    paint(sk) {
      const suit = '#1b1b1e', shirt = '#ededed', head = '#808084';
      paintBase(sk, { top: suit, pants: '#19191b', shoes: '#0b0b0c' });
      // big white shirt front + dark tie
      for (let y = 0; y < 8; y++) { const half = 2.4 - y * 0.18; sk.rect('body', 'front', 4 - half, y, half * 2, 1, shirt, { amt: 0.025, step: 0.5 }); }
      sk.px('body', 'front', 3.6, 0.5, '#2a2a2e', 0.8, 6.5);
      sk.px('body', 'front', 2.2, 0, '#ffffff', 1.4, 1); sk.px('body', 'front', 4.4, 0, '#ffffff', 1.4, 1);
      for (const s of ['L', 'R']) { sk.band('arm' + s, 8.5, 3.5, '#efefef', { amt: 0.025 }); sk.fill('arm' + s, 'bottom', '#efefef'); } // white gloves
      // head: grey mottled mask, black eye slots + vertical slit
      sk.fill('head', 'all', head, { amt: 0.12 });
      sk.fill('head', 'top', shadeC(head, 0.85), { amt: 0.12 });
      sk.rect('head', 'front', 0.75, 3, 2.75, 1.5, '#0c0c0e', { amt: 0.04 }); sk.rect('head', 'front', 4.5, 3, 2.75, 1.5, '#0c0c0e', { amt: 0.04 });
      sk.rect('head', 'front', 3.25, 4, 1.5, 3.5, '#0c0c0e', { amt: 0.04 });
      sk.rect('head', 'front', 2.75, 6, 2.5, 1.5, '#141416', { amt: 0.04 });
      sk.px('head', 'front', 0.75, 4.5, shadeC(head, 0.7), 2.75, 0.5); sk.px('head', 'front', 4.5, 4.5, shadeC(head, 0.7), 2.75, 0.5);
    },
  },
  playerA: {
    name: 'playerA', seed: 61,
    paint(sk) {
      const suit = '#17181d';
      paintBase(sk, { top: suit, pants: '#15161a', shoes: '#0a0a0c' });
      paintSuitFront(sk, { jacket: suit, shirt: '#e4e6e8', tie: '#c46a5c', tieLen: 10 });
      paintCuffs(sk, { cuff: '#e4e6e8', hand: '#d6a891', cuffY: 9.25, cuffH: 0.75 });
      paintHumanHead(sk, { skin: '#d6a891', hair: '#2f2218', iris: '#6a2fd0', mouth: 'grin', fringe: 'flat' }); // 'The Man': purple eyes, toothy grin
    },
  },
  playerB: {
    name: 'playerB', seed: 67,
    paint(sk) {
      const suit = '#202329';
      paintBase(sk, { top: suit, pants: '#1b1d22', shoes: '#0b0b0d' });
      paintSuitFront(sk, { jacket: suit, shirt: '#eceeee', tie: '#1a1b1f', tieLen: 10 });
      paintCuffs(sk, { cuff: '#eceeee', hand: '#b98a6c', cuffY: 9.25, cuffH: 0.75 });
      paintHumanHead(sk, { skin: '#b98a6c', hair: '#33200f', iris: '#3b5fae', fringe: 'side' }); // 'Dad': brown hair, blue eyes (no beard: generic, not a game skin)
    },
  },
};

export function makeCast(name, overrides = {}) {
  const base = CAST[name];
  if (!base) throw new Error('unknown cast member ' + name);
  return makeBlockChar({ ...base, ...overrides, head: { ...(base.head || { type: 'skin' }), ...(overrides.head || {}) } });
}
// story aliases (REFERENCE.md §5): The Man = playerA (holds the house keys), Dad = playerB
CAST.man = CAST.playerA; CAST.dad = CAST.playerB;
export const CAST_NAMES = Object.keys(CAST);
