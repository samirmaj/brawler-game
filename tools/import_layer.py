"""Import a background / foreground image into a stage as a layer.

    # a full background painting (resized to the game height, 360 px)
    python tools/import_layer.py raw/alley.png street alley_bg --parallax 1.0 --no-repeat

    # distant skyline that scrolls slowly and tiles
    python tools/import_layer.py raw/skyline.png street skyline --parallax 0.3

    # a prop on a green background, drawn in FRONT of the fighters
    python tools/import_layer.py raw/fence.png street fence --key --front --parallax 1.2 --x 900 --height 200 --no-repeat

The image is resized (pixel-art friendly), saved as content/stages/<stage>/<name>.png
and its layer entry in stage.json is added or updated. Layers draw in list order:
new layers are inserted after the last back layer (or at the end for --front).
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
from engine.settings import CONTENT, HEIGHT  # noqa: E402
from import_sprites import clean_specks, parse_color, remove_background, resize_rgba  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("stage", help="stage folder name, e.g. street")
    ap.add_argument("name", help="layer name / file name without .png")
    ap.add_argument("--height", type=int, default=HEIGHT, help=f"resize to this height (default {HEIGHT})")
    ap.add_argument("--parallax", type=float, default=1.0)
    ap.add_argument("--x", type=float, default=0)
    ap.add_argument("--y", type=float, help="top edge on screen (default: bottom-aligned)")
    ap.add_argument("--no-repeat", dest="repeat", action="store_false", help="don't tile horizontally")
    ap.add_argument("--front", action="store_true", help="draw in front of the fighters")
    ap.add_argument("--key", action="store_true", help="remove a flat background color (for props)")
    ap.add_argument("--bg", help="background color for --key, like '#00ff00' (default auto)")
    ap.add_argument("--tolerance", type=float, default=0.25)
    ap.add_argument("--colors", type=int, default=0, help="reduce to N colors (0 = off)")
    args = ap.parse_args()

    folder = CONTENT / "stages" / args.stage
    jpath = folder / "stage.json"
    if not jpath.exists():
        sys.exit(f"No stage '{args.stage}' (expected {jpath})")
    arr = np.asarray(Image.open(args.image).convert("RGBA")).astype(np.float32) / 255
    if args.key:
        arr, bg = remove_background(arr, parse_color(args.bg) if args.bg else None, args.tolerance)
        arr[..., 3] = clean_specks(arr[..., 3])
        ys, xs = np.nonzero(arr[..., 3] > 0.5)
        arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    out = resize_rgba(arr, args.height / arr.shape[0])
    if args.key:
        out[..., 3] = (out[..., 3] >= 0.5).astype(np.float32)
    img = Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")
    if args.colors:
        alpha = img.getchannel("A")
        img = img.convert("RGB").quantize(args.colors, method=Image.Quantize.MEDIANCUT,
                                          dither=Image.Dither.NONE).convert("RGBA")
        img.putalpha(alpha)
    path = folder / f"{args.name}.png"
    img.save(path)

    raw = json.loads(jpath.read_text(encoding="utf-8"))
    layers = raw.setdefault("layers", [])
    entry = {"file": path.name, "parallax": args.parallax}
    if args.x:
        entry["x"] = args.x
    entry["y"] = args.y if args.y is not None else HEIGHT - img.height
    if not args.repeat:
        entry["repeat"] = False
    if args.front:
        entry["front"] = True
    for i, l in enumerate(layers):
        if l.get("file") == path.name:
            layers[i] = entry
            break
    else:
        if args.front:
            layers.append(entry)
        else:
            last_back = max((i for i, l in enumerate(layers) if not l.get("front")), default=-1)
            layers.insert(last_back + 1, entry)
    jsonfmt.save(jpath, raw)
    print(f"wrote {path.relative_to(CONTENT.parent)} ({img.width}x{img.height}) and updated stage.json")
    if not args.repeat and args.parallax == 1.0 and img.width < raw.get("length", 0):
        print(f"note: image is {img.width}px wide but the stage is {raw['length']}px long - "
              f"set \"length\" in stage.json to {img.width} or the image will run out")
    print("Press F5 in the game to see it.")


if __name__ == "__main__":
    main()
