"""Make a stand-alone index.html for each deck in this folder.

A deck is deck.json (order, title, fonts), deck.css and one HTML fragment per slide. The fragments are
what the slide editor stores; this script only wraps them in a page a browser can open:

    python docs/slides/build.py          # writes <deck>/index.html for every deck here

Keys in the page: right arrow, space or click = next step, left arrow = back, N = speaker notes, F = full screen.
"""
import html
import json
from pathlib import Path

PAGE = """<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
{fonts}
<style>
* {{ margin: 0 }}
html, body {{ height: 100%; background: #0b1412; overflow: hidden; font: 32px/1.2 sans-serif }}
#fit {{ position: absolute; left: 50%; top: 50%; width: {w}px; height: 1080px; transform-origin: center; }}
#fit > section {{ width: {w}px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: absolute; left: 0; top: 0; isolation: isolate; display: none }}
#fit > section.on {{ display: flex }}
aside {{ display: none }}
h1 {{ font-size: 96px; font-weight: 600 }} h2 {{ font-size: 64px; font-weight: 600 }} h3 {{ font-size: 44px; font-weight: 600 }}
x-shape, x-icon, x-embed {{ display: block }}
#bar {{ position: fixed; left: 0; right: 0; bottom: 0; padding: 8px 16px; font: 14px/1.4 system-ui, sans-serif; color: #9fb5af; display: flex; gap: 16px; justify-content: space-between; opacity: .85 }}
#notes {{ position: fixed; left: 5%; right: 5%; bottom: 40px; padding: 14px 18px; background: #12201dee; color: #eef3f0; font: 18px/1.6 system-ui, sans-serif; border-radius: 10px; display: none }}
</style>
<link rel="stylesheet" href="deck.css">
</head><body>
<div id="fit">
{slides}
</div>
<div id="notes"></div>
<div id="bar"><span id="pos"></span><span>← → 換頁　N 講者備註　F 全螢幕</span></div>
<script>
const slides = [...document.querySelectorAll('#fit > section')], fit = document.getElementById('fit');
let i = Math.max(0, Math.min(slides.length - 1, (parseInt(location.hash.slice(1)) || 1) - 1)), notes = false;
const frags = s => [...s.querySelectorAll('.fragment')];
function show(back) {{
  slides.forEach((s, k) => s.classList.toggle('on', k === i));
  frags(slides[i]).forEach(f => f.classList.toggle('visible', !!back));
  history.replaceState(null, '', '#' + (i + 1));
  document.getElementById('pos').textContent = (i + 1) + ' / ' + slides.length;
  const a = slides[i].querySelector('aside'), n = document.getElementById('notes');
  n.textContent = a ? a.textContent : ''; n.style.display = notes && a ? 'block' : 'none';
}}
function next() {{ const f = frags(slides[i]).find(x => !x.classList.contains('visible')); if (f) f.classList.add('visible'); else if (i < slides.length - 1) {{ i++; show(false); }} }}
function prev() {{ const f = frags(slides[i]).filter(x => x.classList.contains('visible')).pop(); if (f) f.classList.remove('visible'); else if (i > 0) {{ i--; show(true); }} }}
function size() {{ const k = Math.min(innerWidth / {w}, (innerHeight - 34) / 1080); fit.style.transform = `translate(-50%, -50%) scale(${{k}})`; }}
addEventListener('resize', size); size(); show(false);
addEventListener('keydown', e => {{
  if (['ArrowRight', ' ', 'PageDown', 'Enter'].includes(e.key)) {{ e.preventDefault(); next(); }}
  else if (['ArrowLeft', 'PageUp', 'Backspace'].includes(e.key)) {{ e.preventDefault(); prev(); }}
  else if (e.key.toLowerCase() === 'n') {{ notes = !notes; show(true); }}
  else if (e.key.toLowerCase() === 'f') {{ document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(); }}
}});
fit.addEventListener('click', next);
</script>
</body></html>
"""


def build(deck: Path) -> int:
    meta = json.loads((deck / "deck.json").read_text(encoding="utf-8"))
    order = meta["order"] + sorted(p.stem for p in (deck / "slides").glob("*.html") if p.stem not in meta["order"])
    fonts = "\n".join(f'<link rel="stylesheet" href="{html.escape(f["href"])}">' for f in meta.get("faces", {}).values() if f.get("href"))
    slides = "\n".join((deck / "slides" / f"{sid}.html").read_text(encoding="utf-8").strip() for sid in order)
    (deck / "index.html").write_text(PAGE.format(title=html.escape(meta.get("title", deck.name)), fonts=fonts, slides=slides,
                                                 w=1440 if meta.get("size") == "4:3" else 1920), encoding="utf-8")
    return len(order)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for d in sorted(p for p in here.iterdir() if (p / "deck.json").exists()):
        print(f"{d.name}: {build(d)} slides -> {d / 'index.html'}")
