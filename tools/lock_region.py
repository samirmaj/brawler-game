"""Give a part of an animation that hardly moves one clean, shared version in every frame.

    python tools/lock_region.py ally_v2 idle --below 150            # legs from y 150 down
    python tools/lock_region.py ally_v2 idle --below 150 --dry-run  # preview only

AI frames redraw still parts (planted legs, shoes) slightly differently every frame, so
single pixels on the outline come and go and the idle shimmers. This builds a consensus:
a pixel is solid where most frames have it, and takes the colour most frames agree on.
Then the silhouette is cleaned (1-px spurs removed, 1-px notches filled) and any pixel
that became an edge gets the local outline colour. The result replaces the region in
every frame.

Works on the import copy (_import/), so hand edits stay on top, and it is recorded as a
recipe step, so rebuilds repeat it. Preview: art_guides/<fighter>/<animation>_lock.png
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.settings import GUIDES  # noqa: E402
import editlayer  # noqa: E402
import pixelart  # noqa: E402
import recipes  # noqa: E402
from import_sprites import find_fighter  # noqa: E402

N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def shifted(a, dy, dx):
    p = np.pad(a, ((1, 1), (1, 1)) + ((0, 0),) * (a.ndim - 2))
    return p[1 + dy:1 + dy + a.shape[0], 1 + dx:1 + dx + a.shape[1]]


def lum(rgb):
    return rgb[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114])


def consensus(frames, y0):
    """frames: list of (H, W, 4) uint8. Returns the region y0: as (H-y0, W, 4)."""
    st = np.stack([f[y0:] for f in frames])                  # (n, h, w, 4)
    solid = st[..., 3] > 0
    n = len(frames)
    keep = solid.sum(0) * 2 > n
    key = (st[..., 0].astype(np.int64) << 16) | (st[..., 1].astype(np.int64) << 8) | st[..., 2]
    out = np.zeros(st.shape[1:], np.uint8)
    ys, xs = np.nonzero(keep)
    for y, x in zip(ys, xs):
        vals, cnt = np.unique(key[solid[:, y, x], y, x], return_counts=True)
        k = vals[cnt.argmax()]
        out[y, x] = ((k >> 16) & 255, (k >> 8) & 255, k & 255, 255)
    return out


def clean(region, above_row):
    """Remove spurs, fill notches, re-outline new edges. above_row: the row just above the
    region (from the frame) so the top edge isn't treated as a silhouette edge."""
    full = np.concatenate([above_row[None], region], 0)
    a = full[..., 3] > 0
    removed = filled = 0
    for _ in range(3):
        n8 = sum(shifted(a, dy, dx).astype(int) for dy, dx in N8)
        n4 = sum(shifted(a, dy, dx).astype(int) for dy, dx in N4)
        spur = a & ((n8 <= 2) | (n4 <= 1))
        notch = ~a & (n4 >= 3)
        spur[0] = notch[0] = False
        if not spur.any() and not notch.any():
            break
        for y, x in zip(*np.nonzero(notch)):
            cols = [full[y + dy, x + dx] for dy, dx in N4
                    if 0 <= y + dy < a.shape[0] and 0 <= x + dx < a.shape[1] and a[y + dy, x + dx]]
            full[y, x] = min(cols, key=lambda c: lum(c))        # the outline side of the gap
        full[spur] = 0
        removed += int(spur.sum())
        filled += int(notch.sum())
        a = full[..., 3] > 0
    # every silhouette edge pixel should be outline-dark: give light new edges the darkest
    # colour found among nearby edge pixels
    edge = a & ~(sum(shifted(a, dy, dx).astype(int) for dy, dx in N4) == 4)
    edge[0] = False
    L = lum(full)
    recol = 0
    for y, x in zip(*np.nonzero(edge)):
        if L[y, x] < 70:
            continue
        y0, y1, x0, x1 = max(1, y - 3), y + 4, max(0, x - 3), x + 4
        win = edge[y0:y1, x0:x1] & (L[y0:y1, x0:x1] < 70)
        if win.any():
            c = full[y0:y1, x0:x1][win]
            full[y, x] = c[lum(c).argmin()]
            recol += 1
    return full[1:], removed, filled, recol


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("animation")
    ap.add_argument("--below", type=int, required=True, help="lock rows from this y (frame coordinates) down")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    folder = find_fighter(args.fighter)
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    fw, fh = raw["frame_size"]
    anim = raw["animations"][args.animation]
    path = folder / anim["file"]
    pp = editlayer.pristine_path(folder, anim["file"])
    sheet = np.asarray(Image.open(pp if pp.exists() else path).convert("RGBA")).copy()
    n = anim["frames"]
    frames = [sheet[:, i * fw:(i + 1) * fw] for i in range(n)]
    y0 = args.below
    region = consensus(frames, y0)
    region, removed, filled, recol = clean(region, frames[0][y0 - 1])
    pal = pixelart.load_palette(folder)
    if pal is not None:
        # the per-pixel colour vote can leave a pixel unlike all its neighbours: despeckle
        # like the importer does (with the row above for context)
        f = np.concatenate([frames[0][y0 - 1:y0], region], 0).astype(np.float32) / 255
        pixelart.despeckle(f, pal)
        region = (f[1:] * 255 + 0.5).astype(np.uint8)
    before = sheet.copy()
    for i in range(n):
        sheet[y0:, i * fw:(i + 1) * fw] = region
    changed = int((before != sheet).any(-1).sum())
    print(f"locked rows {y0}+ of {n} frames: {changed} px changed; cleanup removed {removed} spur px, "
          f"filled {filled} notches, re-outlined {recol} edge px")

    # preview: before (all frames) / after, legs zoomed
    allm = np.any([f[..., 3] > 0 for f in frames], axis=0)
    xs = np.nonzero(allm[y0:].any(0))[0]
    x0, x1 = max(0, xs.min() - 4), min(fw, xs.max() + 5)
    ya, yb = y0 - 12, fh

    def strip(s):
        bg = np.full((yb - ya, (x1 - x0 + 2) * n, 3), (60, 56, 74), np.uint8)
        for i in range(n):
            c = s[ya:yb, i * fw + x0:i * fw + x1]
            al = c[..., 3:4] / 255.
            bg[:, i * (x1 - x0 + 2):i * (x1 - x0 + 2) + (x1 - x0)] = \
                (c[..., :3] * al + bg[:, :x1 - x0] * (1 - al)).astype(np.uint8)
        return bg
    prev = np.concatenate([strip(before), np.zeros((3, (x1 - x0 + 2) * n, 3), np.uint8), strip(sheet)], 0)
    g = GUIDES / args.fighter
    g.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prev).resize((prev.shape[1] * 5, prev.shape[0] * 5), Image.NEAREST) \
        .save(g / f"{args.animation}_lock.png")
    print("preview (top: before, bottom: after):", g / f"{args.animation}_lock.png")
    if args.dry_run:
        print("(dry run - nothing changed)")
        return
    bdir = folder / "_backup"
    bdir.mkdir(exist_ok=True)
    shutil.copy2(path, bdir / f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
    edits = editlayer.capture(folder, path.name)
    final, note = editlayer.after_import(folder, path.name, np.ascontiguousarray(sheet), edits)
    Image.fromarray(final, "RGBA").save(path)
    if note:
        print(note)
    recipes.record(folder, "lock_region", f"{args.animation}:below{y0}", sys.argv[1:])
    print(f"locked {args.animation} (old version in _backup/, recipe recorded)")


if __name__ == "__main__":
    main()
