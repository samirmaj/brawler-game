"""Remove stray pixels from a fighter's sprite strips: tiny detached specks and
1-pixel-thin slivers left over from background removal or face swaps.

    python tools/clean_sprite.py brute walk          # one animation
    python tools/clean_sprite.py brute               # every animation of the brute
    python tools/clean_sprite.py hero --dry-run      # only report what it would remove

A pixel group is removed when it isn't attached to the body (or only touches it
diagonally / by a 1-px thread) and is smaller than --max-size pixels. The old
PNG goes to _backup/. For anything else, use the viewer's pixel edit mode (E).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from import_sprites import find_fighter  # noqa: E402


def clean_frame(frame: np.ndarray, max_size: int) -> int:
    """Clean one RGBA frame in place. Returns how many pixels were removed."""
    solid = frame[..., 3] > 0
    if not solid.any():
        return 0
    # 1) cut 1-px threads: pixels only survive the "opening" if they belong to something
    #    at least 2 px thick; then everything attached to the main body comes back
    core = ndimage.binary_opening(solid, structure=np.ones((2, 2)))
    labels, n = ndimage.label(core)
    if n == 0:
        return 0
    sizes = ndimage.sum(core, labels, range(1, n + 1))
    keep_core = np.isin(labels, 1 + np.nonzero(sizes >= max_size)[0])
    # grow back into the original pixels (restores outlines and thin details attached to the body)
    body = ndimage.binary_dilation(keep_core, iterations=2) & solid
    # 2) anything left over that isn't part of the body and is small is a speck
    stray = solid & ~body
    sl, sn = ndimage.label(stray, structure=np.ones((3, 3)))
    removed = 0
    if sn:
        ssizes = ndimage.sum(stray, sl, range(1, sn + 1))
        for i, s in enumerate(ssizes):
            if s < max_size:
                frame[sl == i + 1] = 0
                removed += int(s)
    return removed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("animation", nargs="?", help="default: all animations")
    ap.add_argument("--max-size", type=int, default=40, help="largest stray group to remove, in pixels")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    folder = find_fighter(args.fighter)
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    fw = raw.get("frame_size", [192, 192])[0]
    anims = raw["animations"]
    names = [args.animation] if args.animation else list(anims)
    done = set()
    for name in names:
        file = anims[name]["file"]
        if file in done or not (folder / file).exists():
            continue
        done.add(file)
        path = folder / file
        sheet = np.asarray(Image.open(path).convert("RGBA")).copy()
        total = []
        for i in range(sheet.shape[1] // fw):
            total.append(clean_frame(sheet[:, i * fw:(i + 1) * fw], args.max_size))
        if sum(total):
            print(f"{file}: removed {sum(total)} stray px (per frame: {total})")
            if not args.dry_run:
                bdir = folder / "_backup"
                bdir.mkdir(exist_ok=True)
                shutil.copy2(path, bdir / f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
                Image.fromarray(sheet).save(path)
        else:
            print(f"{file}: clean")


if __name__ == "__main__":
    main()
