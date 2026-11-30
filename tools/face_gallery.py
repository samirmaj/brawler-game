"""Every face of a character side by side, to pick the best-drawn ones.

    python tools/face_gallery.py ally_v2              # all animations
    python tools/face_gallery.py ally_v2 idle punch   # some

Writes art_guides/<fighter>/face_gallery.png: one zoomed head per frame, labelled
"animation:frame" (the name to use with patch_frame.py --from), plus an eye check:
how many eye-white pixels the face has. A low number means an eye came out as a
dark blob (no white), the most common way a face loses its look after import.
Faces are ranked best-first per animation row.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.settings import GUIDES  # noqa: E402
from import_sprites import find_fighter, head_center_x  # noqa: E402

Z = 6


def font(size):
    for f in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def head_box(f, size=52):
    """(y0, x0) of a size x size box around the head (top of the sprite, centred on the hood)."""
    m = f[..., 3] > 0
    top = int(np.nonzero(m.any(1))[0][0])
    cx = head_center_x(m)
    return max(0, top - 2), max(0, int(cx - size / 2))


def eye_whites(head):
    """Light, low-saturation pixels surrounded by skin and dark lashes: eye whites.
    The hood is light too, so only pixels with skin within 2 px count."""
    rgb = head[..., :3].astype(int)
    a = head[..., 3] > 0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = (r * 299 + g * 587 + b * 114) / 1000
    sat = rgb.max(-1) - rgb.min(-1)
    light = a & (lum > 175) & (sat < 60)
    skin = a & (r > 170) & (r - b > 45) & (g > 100)
    near = np.zeros_like(skin)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            near |= np.roll(skin, (dy, dx), (0, 1))
    dark = a & (lum < 70)
    near_dark = np.zeros_like(dark)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            near_dark |= np.roll(dark, (dy, dx), (0, 1))
    return int((light & near & near_dark).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("animations", nargs="*")
    ap.add_argument("--size", type=int, default=52, help="head box size in game px")
    args = ap.parse_args()
    folder = find_fighter(args.fighter)
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    fw, fh = raw["frame_size"]
    names = args.animations or list(raw["animations"])
    S = args.size
    rows = []
    for name in names:
        a = raw["animations"][name]
        sheet = np.asarray(Image.open(folder / a["file"]).convert("RGBA"))
        heads = []
        for i in range(a["frames"]):
            f = sheet[:, i * fw:(i + 1) * fw]
            if not (f[..., 3] > 0).any():
                continue
            y0, x0 = head_box(f, S)
            h = np.zeros((S, S, 4), np.uint8)
            c = f[y0:y0 + S, x0:x0 + S]
            h[:c.shape[0], :c.shape[1]] = c
            heads.append((eye_whites(h), i + 1, h))
        rows.append((name, heads))

    f_lab, f_small = font(16), font(13)
    cell = S * Z + 10
    W = 150 + cell * max(len(h) for _, h in rows)
    H = sum(cell + 30 for _ in rows) + 10
    out = Image.new("RGB", (W, H), (28, 26, 36))
    d = ImageDraw.Draw(out)
    y = 10
    best = []
    for name, heads in rows:
        d.text((10, y + cell // 2 - 10), name, fill=(255, 230, 120), font=f_lab)
        hi = max((e for e, _, _ in heads), default=1) or 1
        for k, (eyes, idx, h) in enumerate(heads):
            x = 150 + k * cell
            bg = Image.new("RGBA", (S, S), (60, 56, 74, 255))
            bg.alpha_composite(Image.fromarray(h, "RGBA"))
            out.paste(bg.convert("RGB").resize((S * Z, S * Z), Image.NEAREST), (x, y))
            ok = eyes >= 0.6 * hi and eyes >= 3
            col = (120, 230, 120) if ok else (255, 110, 90)
            d.rectangle([x - 2, y - 2, x + S * Z + 1, y + S * Z + 1], outline=col, width=2)
            d.text((x, y + S * Z + 4), f"{name}:{idx}   eye whites {eyes}", fill=col, font=f_small)
            best.append((eyes, f"{name}:{idx}"))
        y += cell + 30
    path = GUIDES / args.fighter / "face_gallery.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)
    best.sort(reverse=True)
    print("gallery:", path)
    print("most eye white:", ", ".join(f"{n} ({e})" for e, n in best[:8]))
    print("least:         ", ", ".join(f"{n} ({e})" for e, n in best[-6:]))


if __name__ == "__main__":
    main()
