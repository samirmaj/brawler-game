"""Build a character's expression library from a sheet of close-up faces.

    python tools/import_expressions.py raw/hero_faces.png hero --names neutral,fierce,smile,shout
    python tools/import_expressions.py raw/hero_idle2.jpg hero --poses 5,6 --names front,fierce

Each detected pose (head-and-shoulders close-up, left to right) is scaled so its
head is exactly as wide as the head in the fighter's idle sprite, mapped onto the
locked palette with a dark outline, and saved as
content/<kind>/<fighter>/expressions/<name>.png. Stamp one onto frames with:

    python tools/patch_frame.py hero jump_kick --expression fierce --to 2 3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from import_sprites import (clean_specks, detect_frames, find_fighter, head_width,  # noqa: E402
                            reference_head_width, remove_background, resize_rgba)
import pixelart  # noqa: E402
import recipes  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("fighter")
    ap.add_argument("--names", required=True, help="comma-separated names, one per pose (left to right)")
    ap.add_argument("--poses", help="which detected poses to use, e.g. 5,6 (default: all, in order)")
    ap.add_argument("--tolerance", type=float, default=0.25)
    args = ap.parse_args()

    folder = find_fighter(args.fighter)
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    ref = reference_head_width(folder, raw)
    if ref is None:
        sys.exit("import the idle first: faces are sized to match the idle's head")
    pal = pixelart.load_palette(folder)

    arr = np.asarray(Image.open(args.image).convert("RGBA")).astype(np.float32) / 255
    arr, _ = remove_background(arr, None, args.tolerance)
    arr[..., 3] = clean_specks(arr[..., 3])
    found = detect_frames(arr[..., 3], None)
    picks = [int(v) for v in args.poses.split(",")] if args.poses else list(range(1, len(found) + 1))
    names = args.names.split(",")
    if len(names) != len(picks):
        sys.exit(f"{len(names)} names for {len(picks)} poses (found {len(found)} poses in the sheet)")
    out_dir = folder / "expressions"
    out_dir.mkdir(exist_ok=True)
    for name, n in zip(names, picks):
        if not 1 <= n <= len(found):
            sys.exit(f"pose {n} doesn't exist ({len(found)} found)")
        (r0, r1, c0, c1), own = found[n - 1]
        face = arr[r0:r1, c0:c1].copy()
        face[..., 3] *= own
        s = ref / head_width(face[..., 3] > 0.5)
        small = resize_rgba(face, s)  # big reduction: average first, the palette makes it crisp again
        small[..., 3] = (small[..., 3] >= 0.5)
        if pal is not None:
            pixelart.map_to_palette([small], pal)
            pixelart.enforce_outline(small, pixelart.outline_color(pal))
            pixelart.despeckle(small, pal)
        img = Image.fromarray((small * 255 + 0.5).astype(np.uint8), "RGBA")
        img.save(out_dir / f"{name}.png")
        print(f"expression '{name}': pose {n} -> {img.width}x{img.height} (head {ref:.0f}px wide like the idle)")
    recipes.record(folder, "import_expressions", ",".join(names), sys.argv[1:])
    print(f"saved in {out_dir.relative_to(folder.parent.parent.parent)}. Use: "
          f"python tools/patch_frame.py {args.fighter} <animation> --expression <name> --to <frames>")


if __name__ == "__main__":
    main()
