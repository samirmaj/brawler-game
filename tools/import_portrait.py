"""Import a HUD portrait (head-and-shoulders picture) for a fighter.

    python tools/import_portrait.py raw/hero_face.png hero
    python tools/import_portrait.py raw/hero_idle2.jpg hero --pose 6      # pose 6 of a sheet
    python tools/import_portrait.py raw/brute_ref.jpg brute --crop 598,543,182,182

A flat background (green screen) is removed automatically. With --pose N the
N-th detected pose of a sprite sheet is used (same numbering as the
import_sprites preview). By default the picture is snapped to true pixels and
mapped onto the fighter's locked palette, like its sprites. It's fitted into
the HUD portrait frame, saved as portrait.png and set in fighter.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import jsonfmt  # noqa: E402
from engine.settings import u  # noqa: E402
from import_sprites import clean_specks, detect_frames, find_fighter, remove_background, resize_rgba  # noqa: E402
import pixelart  # noqa: E402
import recipes  # noqa: E402


def default_size():
    """Inner size of the HUD portrait frame at this resolution."""
    return round(u(52)) - 2 * max(2, round(u(4)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("fighter")
    ap.add_argument("--pose", type=int, help="use the N-th pose detected in a sheet")
    ap.add_argument("--crop", help="x,y,w,h region of the source image")
    ap.add_argument("--size", type=int, default=default_size(), help="portrait size in px (default fits the HUD frame)")
    ap.add_argument("--no-key", action="store_true", help="don't remove the background")
    ap.add_argument("--smooth", action="store_true", help="no pixel snapping / palette")
    args = ap.parse_args()

    folder = find_fighter(args.fighter)
    arr = np.asarray(Image.open(args.image).convert("RGBA")).astype(np.float32) / 255
    if not args.no_key:
        arr, _ = remove_background(arr, None, 0.25)
        arr[..., 3] = clean_specks(arr[..., 3])
    if args.pose:
        found = detect_frames(arr[..., 3], None)
        if not 1 <= args.pose <= len(found):
            sys.exit(f"--pose {args.pose}: only {len(found)} poses found")
        (r0, r1, c0, c1), own = found[args.pose - 1]
        arr = arr[r0:r1, c0:c1].copy()
        arr[..., 3] *= own
    elif args.crop:
        x, y, w, h = (int(v) for v in args.crop.split(","))
        arr = arr[y:y + h, x:x + w]
        ys, xs = np.nonzero(arr[..., 3] > 0.5)
        arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if not args.smooth:
        arr = pixelart.snap(arr)
        print(f"snapped to true pixels: {arr.shape[1]}x{arr.shape[0]}")
    # square: keep the top (the face) and center horizontally, shoulders on the bottom edge
    h, w = arr.shape[:2]
    side = max(h, w)
    sq = np.zeros((side, side, 4), np.float32)
    ox = (side - w) // 2
    sq[side - h:, ox:ox + w] = arr
    if args.smooth:
        out = resize_rgba(sq, args.size / side)
    else:
        img = Image.fromarray((sq * 255 + 0.5).astype(np.uint8), "RGBA").resize((args.size, args.size), Image.NEAREST)
        out = np.asarray(img).astype(np.float32) / 255
        out[..., 3] = (out[..., 3] >= 0.5)
        pal = pixelart.load_palette(folder)
        if pal is not None:
            pixelart.map_to_palette([out], pal)
            pixelart.enforce_outline(out, pixelart.outline_color(pal))
    img = Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")
    img.save(folder / "portrait.png")
    jpath = folder / "fighter.json"
    raw = json.loads(jpath.read_text(encoding="utf-8"))
    raw["portrait"] = "portrait.png"
    jsonfmt.save(jpath, raw)
    recipes.record(folder, "import_portrait", "portrait", sys.argv[1:])
    print(f"wrote {folder.name}/portrait.png ({args.size}x{args.size}) and set it in fighter.json (recipe recorded)")


if __name__ == "__main__":
    main()
