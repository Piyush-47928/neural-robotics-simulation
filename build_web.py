"""Embed a trained model into the browser demo:  python build_web.py [model.json]"""
import sys
from pathlib import Path

root = Path(__file__).parent
model = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "models/pretrained.json"
html = (root / "docs/template.html").read_text(encoding="utf-8")
html = html.replace("/*MODEL*/null", model.read_text().strip())
(root / "docs/index.html").write_text(html, encoding="utf-8")
print("Wrote docs/index.html")
