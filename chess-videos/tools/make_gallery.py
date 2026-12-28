#!/usr/bin/env python3
"""Build gallery/index.html: a preview page listing every finished video with
its title, description and hashtags. Videos are referenced by relative path
(gallery/videos/<id>.mp4, copied from out/)."""
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GAL = ROOT / "gallery"


def duration(p: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
        capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def main() -> None:
    (GAL / "videos").mkdir(parents=True, exist_ok=True)
    cards = []
    total = 0.0
    for sp in sorted((ROOT / "scripts").glob("*.json")):
        vid = sp.stem
        if vid.startswith("00-"):
            continue
        mp4 = ROOT / "out" / f"{vid}.mp4"
        if not mp4.exists():
            print("missing video for", vid, file=sys.stderr)
            continue
        d = json.loads(sp.read_text(encoding="utf-8"))
        shutil.copy2(mp4, GAL / "videos" / mp4.name)
        dur = duration(mp4)
        total += dur
        tags = " ".join(d.get("hashtags", []))
        copy_text = f"{d['title']}\n\n{d.get('description', '')}\n\n{tags}"
        e = html.escape
        cards.append(f"""
    <article class="card" id="v{e(vid[:2])}">
      <video controls preload="none" playsinline poster="posters/{e(vid)}.jpg" src="videos/{e(mp4.name)}"></video>
      <div class="body">
        <p class="meta"><span class="num">{e(vid[:2])}</span><span class="dur">{int(dur // 60)}:{int(dur % 60):02d}</span></p>
        <h2>{e(d['title'])}</h2>
        <p class="desc">{e(d.get('description', ''))}</p>
        <p class="tags">{e(tags)}</p>
        <button type="button" class="copy" data-copy="{e(copy_text, quote=True)}">Başlık ve açıklamayı kopyala</button>
        <p class="file">Dosya: <code>{e(mp4.name)}</code></p>
      </div>
    </article>""")
        # poster frame (first hook frame)
        (GAL / "posters").mkdir(exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "1.0", "-i", str(mp4), "-frames:v", "1",
                        "-vf", "scale=540:-1", "-q:v", "4", str(GAL / "posters" / f"{vid}.jpg")], check=True)

    n = len(cards)
    page = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>Satranç Shorts arşivi</title>
<meta name="claude:search" content="Dikey satranç ders videolarının önizleme sayfası. Her kartta videonun oynatıcısı, Türkçe başlığı, açıklaması ve etiketleri bulunur; başlık ve açıklama tek tıkla kopyalanır. Koyu zemin üzerinde krem ve kahverengi satranç tahtası renklerinde bir video galerisi.">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Poppins:wght@500;700&family=Source+Sans+3:wght@400;600&display=swap">
<style>
:root {{
  /* layout: a responsive grid of portrait video cards, summary line on top */
  --bg: #0d1117;
  --panel: #161c26;
  --line: #2a3342;
  --cream: #ecd9b9;
  --brown: #a9795a;
  --text: #e8e4da;
  --muted: #9aa3b2;
  --display: "Poppins", "Segoe UI", system-ui, sans-serif;
  --body: "Source Sans 3", "Segoe UI", system-ui, sans-serif;
  color-scheme: dark;
}}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; }}
body {{ background: var(--bg); color: var(--text); font-family: var(--body); font-size: 16px; line-height: 1.5; }}
header {{ max-width: 1240px; margin: 0 auto; padding: 40px 20px 8px; }}
h1 {{ font-family: var(--display); font-weight: 700; font-size: 1.9rem; margin: 0 0 6px; text-wrap: balance; }}
header p {{ margin: 0; color: var(--muted); max-width: 65ch; }}
header strong {{ color: var(--cream); font-weight: 600; }}
main {{ max-width: 1240px; margin: 0 auto; padding: 24px 20px 64px; display: grid; gap: 24px;
  grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); }}
.card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 14px; overflow: hidden;
  display: flex; flex-direction: column; min-width: 0; }}
video {{ display: block; width: 100%; aspect-ratio: 9 / 16; background: #000; }}
.body {{ padding: 14px 16px 16px; display: flex; flex-direction: column; gap: 8px; flex: 1; }}
.meta {{ margin: 0; display: flex; justify-content: space-between; align-items: center;
  font-variant-numeric: tabular-nums; color: var(--muted); font-size: .9rem; }}
.num {{ font-family: var(--display); font-weight: 700; color: var(--bg); background: var(--cream);
  border-radius: 6px; padding: 0 8px; }}
h2 {{ font-family: var(--display); font-weight: 700; font-size: 1.05rem; line-height: 1.3; margin: 0; text-wrap: balance; }}
.desc {{ margin: 0; font-size: .95rem; }}
.tags {{ margin: 0; font-size: .85rem; color: var(--brown); overflow-wrap: anywhere; }}
.copy {{ margin-top: auto; font: 600 .9rem var(--body); color: var(--bg); background: var(--cream); border: 0;
  border-radius: 8px; padding: 9px 12px; cursor: pointer; }}
.copy:hover {{ background: #f6e8cf; }}
.copy:focus-visible, video:focus-visible {{ outline: 3px solid var(--brown); outline-offset: 2px; }}
.file {{ margin: 0; font-size: .8rem; color: var(--muted); }}
code {{ font-size: .8rem; overflow-wrap: anywhere; }}
</style>
</head>
<body>
<header>
  <h1>Satranç Shorts arşivi</h1>
  <p><strong>{n} video</strong>, toplam {int(total // 60)} dakika {int(total % 60)} saniye. Hepsi 1080×1920, seslendirmesiz (yalnızca hafif taş sesleri); altyazı zamanlaması kendi sesinle okuman için aynı bırakıldı. Oynatmak için karta dokun; başlık, açıklama ve etiketleri tek tıkla kopyalayabilirsin.</p>
</header>
<main>{''.join(cards)}
</main>
<script>
document.querySelectorAll('.copy').forEach(function (b) {{
  b.addEventListener('click', function () {{
    var label = b.textContent;
    navigator.clipboard.writeText(b.dataset.copy).then(function () {{
      b.textContent = 'Kopyalandı';
    }}).catch(function () {{
      b.textContent = 'Kopyalanamadı, metni elle seç';
    }}).finally(function () {{
      setTimeout(function () {{ b.textContent = label; }}, 1800);
    }});
  }});
}});
document.addEventListener('play', function (ev) {{
  document.querySelectorAll('video').forEach(function (v) {{ if (v !== ev.target) v.pause(); }});
}}, true);
</script>
</body>
</html>
"""
    (GAL / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {GAL / 'index.html'} with {n} videos, total {total:.0f}s")


if __name__ == "__main__":
    main()
