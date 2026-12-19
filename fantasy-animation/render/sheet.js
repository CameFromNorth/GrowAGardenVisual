// npm run sheet [-- --shots s04,s05 --cols 10 --scale 0.5 --out build/sheet.jpg]
// Contact sheet: 2 frames per shot (25% and 75%), labelled. Uses one browser.
import fs from 'node:fs';
import path from 'node:path';
import { openEngine, parseArgs, loadTimeline, ROOT, SCRATCH } from './lib.js';
import { spawnSync } from 'node:child_process';

const a = parseArgs();
const tl = loadTimeline();
const ids = a.shots ? String(a.shots).split(',') : tl.shots.map((s) => s.id);
const scale = parseFloat(a.scale ?? 0.4);
const out = path.resolve(ROOT, a.out ?? 'build/sheet.jpg');
const dir = path.join(SCRATCH, 'sheet'); fs.rmSync(dir, { recursive: true, force: true }); fs.mkdirSync(dir, { recursive: true });
const eng = await openEngine({ scale });
const tiles = [];
for (const id of ids) {
  const s = tl.shots.find((x) => x.id === id); if (!s) continue;
  for (const p of [0.25, 0.75]) {
    const t = s.start + p * (s.end - s.start);
    const f = path.join(dir, `${id}_${p}.jpg`);
    fs.writeFileSync(f, await eng.capture(t, 'jpeg', 0.9));
    tiles.push({ f, label: `${id} ${Math.round(p * 100)}%  t=${t.toFixed(1)}` });
    process.stdout.write('.');
  }
}
await eng.close();
// compose with a small python/PIL script (labels drawn on each tile)
const cols = parseInt(a.cols ?? Math.min(10, tiles.length));
const py = `
import sys, json
from PIL import Image, ImageDraw, ImageFont
tiles = json.loads(sys.argv[1]); cols = int(sys.argv[2]); out = sys.argv[3]
ims = [Image.open(t['f']) for t in tiles]
w = 216; h = int(ims[0].height * w / ims[0].width)
rows = (len(ims) + cols - 1) // cols
sheet = Image.new('RGB', (cols * w, rows * (h + 22)), (18, 18, 24))
d = ImageDraw.Draw(sheet)
try: font = ImageFont.truetype('DejaVuSans-Bold.ttf', 13)
except Exception: font = ImageFont.load_default()
for i, (im, t) in enumerate(zip(ims, tiles)):
    x, y = (i % cols) * w, (i // cols) * (h + 22)
    sheet.paste(im.resize((w, h), Image.LANCZOS), (x, y + 22))
    d.text((x + 4, y + 4), t['label'], fill=(255, 220, 120), font=font)
sheet.save(out, quality=88)
`;
const r = spawnSync('python3', ['-c', py, JSON.stringify(tiles), String(cols), out], { stdio: 'inherit' });
console.log(r.status === 0 ? `\nwrote ${out}` : '\nsheet compose failed');
