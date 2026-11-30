"""Track the colours of a character across generated sheets (versions).

Nano drifts: a lighter-skin prompt also changes the hair, the hoodie and more.
This tool measures each material on every sheet (skin, hair, hood, shirt,
jacket, jeans, shoes, soles), stores the dark / mid / light shade of each in
the character's color_versions.json, and draws a chart that compares them, so
you can pick a version later or build an optimised palette from the best parts.

    python tools/color_versions.py ally_v2 raw/ally_v2/*.jpg
    python tools/color_versions.py ally_v2 raw/ally_v2/walk_b_green.jpg --label "green, standard"
    python tools/color_versions.py ally_v2 --chart          # just redraw the chart

Chart: art_guides/<fighter>/color_versions.png (one row per sheet).
"""
import argparse
import colorsys
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import jsonfmt  # noqa: E402
from engine.settings import GUIDES, ROOT  # noqa: E402
from import_sprites import find_fighter, remove_background  # noqa: E402

FILE = "color_versions.json"
# material: (hue range in degrees or None, sat range, value range, figure rows as fraction from the top)
MATERIALS = {
    "skin":   ((5, 40), (0.18, 0.65), (0.45, 1.00), (0.00, 0.75)),
    "hair":   ((5, 40), (0.30, 0.90), (0.10, 0.45), (0.00, 0.35)),
    "hood":   (None, (0.00, 0.10), (0.50, 1.00), (0.00, 0.28)),
    "shirt":  (None, (0.00, 0.10), (0.45, 1.00), (0.30, 0.55)),
    "jacket": (None, (0.00, 1.00), (0.00, 0.20), (0.22, 0.60)),
    "jeans":  ((195, 235), (0.20, 1.00), (0.20, 1.00), (0.45, 0.95)),
    "shoes":  ((-25, 15), (0.35, 1.00), (0.15, 0.75), (0.80, 1.00)),
    "soles":  (None, (0.00, 0.15), (0.70, 1.00), (0.88, 1.00)),
}


def figures(path: Path):
    """The keyed figures of a sheet (labels and specks left out)."""
    src = np.asarray(Image.open(path).convert("RGBA")).astype(np.float32) / 255
    keyed, _ = remove_background(src, None, 0.25)
    solid = keyed[..., 3] > 0.5
    labels, n = ndimage.label(solid, structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndimage.find_objects(labels)):
        h = sl[0].stop - sl[0].start
        if h > 0.12 * solid.shape[0]:   # a character, not a text label
            m = labels[sl] == i + 1
            out.append((keyed[sl][..., :3], m))
    return out


def measure(path: Path) -> dict:
    samples = {k: [] for k in MATERIALS}
    for rgb, m in figures(path):
        H = m.shape[0]
        rows = np.repeat((np.arange(H) / H)[:, None], m.shape[1], 1)
        mx, mn = rgb.max(-1), rgb.min(-1)
        v = mx
        s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
        hsv = np.array(colorsys.rgb_to_hsv(1, 0, 0))  # noqa: F841 (keeps import used)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        d = np.maximum(mx - mn, 1e-6)
        h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
        h = np.where(h > 180, h - 360, h)   # reds around 0 stay together (-180..180)
        for name, (hr, sr, vr, yr) in MATERIALS.items():
            sel = m & (s >= sr[0]) & (s <= sr[1]) & (v >= vr[0]) & (v <= vr[1]) & (rows >= yr[0]) & (rows <= yr[1])
            if hr is not None:
                hh = np.where(h < -60, h + 360, h) if hr[0] >= 0 else h
                sel &= (hh >= hr[0]) & (hh <= hr[1])
            samples[name].append(rgb[sel])
    res = {}
    for name, parts in samples.items():
        px = np.concatenate(parts) if parts else np.zeros((0, 3))
        if len(px) < 30:
            continue
        lum = px @ np.array([0.299, 0.587, 0.114])
        q = np.quantile(lum, [0.15, 0.5, 0.85])
        shades = []
        for t in q:
            near = px[np.abs(lum - t) <= np.quantile(np.abs(lum - t), 0.1) + 1e-6]
            shades.append("#" + "".join(f"{int(round(c * 255)):02x}" for c in np.median(near, 0)))
        res[name] = {"dark": shades[0], "mid": shades[1], "light": shades[2], "pixels": int(len(px))}
    return res


def hex2rgb(s):
    return tuple(int(s[i:i + 2], 16) for i in (1, 3, 5))


def chart(folder: Path, data: dict, out: Path):
    sheets = data["sheets"]
    names = list(MATERIALS)
    sw, rh, lw = 30, 64, 300
    cw = sw * 3 + 14
    img = Image.new("RGB", (lw + cw * len(names), 28 + rh * len(sheets)), (36, 36, 44))
    d = ImageDraw.Draw(img)
    for j, n in enumerate(names):
        d.text((lw + j * cw + 4, 8), n, fill=(255, 230, 120))
    for i, (key, rec) in enumerate(sheets.items()):
        y = 28 + i * rh
        d.text((6, y + 8), key, fill=(230, 230, 230))
        d.text((6, y + 26), rec.get("label", ""), fill=(150, 200, 255))
        for j, n in enumerate(names):
            c = rec["colors"].get(n)
            x = lw + j * cw
            if not c:
                d.text((x + 4, y + 20), "-", fill=(120, 120, 120))
                continue
            for k, shade in enumerate(("dark", "mid", "light")):
                d.rectangle([x + k * sw, y + 4, x + (k + 1) * sw - 2, y + 40], fill=hex2rgb(c[shade]))
            d.text((x, y + 44), c["mid"], fill=(170, 170, 170))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("sheets", nargs="*")
    ap.add_argument("--label", default="", help="a note for these sheets, e.g. 'lighter skin prompt'")
    ap.add_argument("--chart", action="store_true", help="only redraw the chart")
    args = ap.parse_args()
    folder = find_fighter(args.fighter)
    path = folder / FILE
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "_comment": "Colours of this character per generated sheet (dark / mid / light shade of each "
                    "material), written by tools/color_versions.py. Use it to pick a version or build a palette.",
        "sheets": {}}
    for s in args.sheets:
        p = Path(s)
        try:
            key = p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            key = p.as_posix()
        colors = measure(p)
        old = data["sheets"].get(key, {})
        data["sheets"][key] = {"label": args.label or old.get("label", ""),
                               "measured": time.strftime("%Y-%m-%d"), "colors": colors}
        print(f"{key}: " + ", ".join(f"{n} {c['mid']}" for n, c in colors.items()))
    if args.sheets:
        jsonfmt.save(path, data)
    out = GUIDES / args.fighter / "color_versions.png"
    chart(folder, data, out)
    print("chart:", out)


if __name__ == "__main__":
    main()
