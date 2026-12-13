"""Build the static demo: dist/index.html + dist/bundle.json (offline mock data, no backend).

    python scripts/build_demo.py

Open dist/index.html through any static web server, or publish the two files together.
"""
import json
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))

from aief.server import bundle  # noqa: E402

dist = root / "dist"
dist.mkdir(exist_ok=True)
data = bundle.build(root / "usecases", preview_cases=3, mode="demo")
(dist / "bundle.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
shutil.copy(root / "src" / "aief" / "server" / "static" / "index.html", dist / "index.html")
print(f"dist/bundle.json {(dist / 'bundle.json').stat().st_size / 1024:.0f} KB, {len(data['usecases'])} use cases, {len(data['hitl']['items'])} review items")
