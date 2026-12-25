"""Crop openly licensed photos into the app's example pets, with credits."""
import json
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
PICKS = [("001", "003", "Gillie", "Selangor"), ("047", "048", "Ms. Squeaky", "Penang"), ("086", "088", "Ellie", "Selangor"),
         ("094", "098", "Cola", "Johor"), ("144", "145", "Bo", "Selangor"), ("148", "149", "Vorli", "Penang"),
         ("167", "170", "Eddi", "Johor"), ("187", "191", "Reks", "Selangor")]
meta = {r["file"][:3]: r for r in json.loads((ROOT / "data/commons/meta.json").read_text())}
out = ROOT / "app/examples"
out.mkdir(exist_ok=True)


def crop(key):
    img = ImageOps.exif_transpose(Image.open(ROOT / f"data/commons/{key}.jpg")).convert("RGB")
    mask = Image.open(ROOT / f"artifacts/commons/{key}.png")
    k = img.width / mask.width
    l, t, r, b = (v * k for v in mask.getbbox())
    s = min(max(r - l, b - t) * 1.15, *img.size)
    x = min(max((l + r - s) / 2, 0), img.width - s)
    y = min(max((t + b - s) / 2, 0), img.height - s)
    img.crop([round(v) for v in (x, y, x + s, y + s)]).resize((480, 480)).save(out / f"{key}.jpg", quality=85)
    m = meta[key]
    return {"src": f"examples/{key}.jpg", "title": m["title"][5:], "author": m["author"] or "Unknown",
            "licence": m["licence"], "licenceUrl": m["licence_url"], "page": m["page"]}


pets = [{"id": f"example-{a}", "name": n, "area": area, "type": meta[a]["type"], "registered": crop(a), "found": crop(b)}
        for a, b, n, area in PICKS]
(out / "examples.json").write_text(json.dumps(pets, ensure_ascii=False, indent=1))
for p in pets:
    print(p["name"], *[(p[k]["licence"], p[k]["author"][:40]) for k in ("registered", "found")])
