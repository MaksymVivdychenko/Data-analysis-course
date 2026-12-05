"""Скріншоти результатів demo.ipynb у docs/ (headless Chrome/Edge).
Запуск: python tools/screenshots.py  (після виконання demo.ipynb)"""
import base64
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import mistune
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "chrome", "msedge", "chromium"]
CSS = """body{font-family:Segoe UI,Arial,sans-serif;font-size:15px;line-height:1.45;color:#1f2328;background:#fff;
margin:0;padding:24px 32px;width:1060px} table{border-collapse:collapse;font-size:13px;margin:8px 0}
td,th{border:1px solid #d0d7de;padding:3px 8px} th{background:#f6f8fa} code{background:#f2f4f7;padding:1px 4px;border-radius:4px}
pre{background:#f6f8fa;padding:10px;border-radius:6px;font-size:13px;overflow:hidden} blockquote{margin:8px 0;padding:4px 12px;
border-left:4px solid #8c959f;background:#f6f8fa} h2{border-bottom:1px solid #d0d7de;padding-bottom:4px} img{max-width:1000px}"""

# (файл, номер комірки, індекс виводу або None = усі markdown-виводи, обрізати текст до підрядка)
SHOTS = [
    ("1_eda_users.png", 6, 0, None),
    ("2_hypotheses.png", 9, 0, None),
    ("3_nl2pandas.png", 11, None, "## ❓ Порівняй"),
    ("4_anomaly_trial_rate.png", 13, None, None),
    ("5_executive_summary.png", 16, 0, None),
]


def browser():
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b
    raise SystemExit("Не знайдено Chrome/Edge")


def cell_html(cell, idx, stop):
    parts = []
    outs = [o for o in cell.get("outputs", []) if "data" in o]
    for k, o in enumerate(outs):
        d = o["data"]
        if "text/markdown" in d and (idx is None or k == idx):
            text = "".join(d["text/markdown"])
            if stop and text.startswith(stop):  # далі не знімаємо
                break
            parts.append(mistune.html(text))
        elif "image/png" in d and idx is None:
            parts.append(f'<img src="data:image/png;base64,{d["image/png"].strip()}">')
    return "\n".join(parts)


def trim(path):
    im = Image.open(path).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    if bbox:
        im.crop((0, 0, im.width, min(im.height, bbox[3] + 24))).save(path)


def main():
    nb = json.loads((ROOT / "demo.ipynb").read_text(encoding="utf-8"))
    DOCS.mkdir(exist_ok=True)
    exe = browser()
    with tempfile.TemporaryDirectory() as tmp:
        for name, cell, idx, stop in SHOTS:
            body = cell_html(nb["cells"][cell], idx, stop)
            page = Path(tmp) / (name + ".html")
            page.write_text(f"<meta charset='utf-8'><style>{CSS}</style>{body}", encoding="utf-8")
            out = DOCS / name
            subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--screenshot={out}",
                            "--window-size=1124,6000", page.as_uri()], check=True, capture_output=True, timeout=120)
            trim(out)
            print(name, Image.open(out).size)


if __name__ == "__main__":
    main()
