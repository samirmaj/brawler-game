"""Fit a move's hitbox to the striking limb in its sprite frames.

    python tools/auto_hitbox.py hero punch_finisher --active 1-3
    python tools/auto_hitbox.py hero jump_kick --active 1-2 --limb leg
    python tools/auto_hitbox.py hero punch            # keeps the current active frames
    python tools/auto_hitbox.py ally_v2 punch --active 3-3 --front   # jab: only the fist in front

Anything in the active frames that sticks out of the fighter's hurtbox (in front
of it or above it) is treated as the fist / boot, and the hitbox becomes the
box around it plus a little padding. Frames are numbered from 0, as in
fighter.json. Fine-tune in the viewer afterwards if needed.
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
from import_sprites import find_fighter  # noqa: E402
import recipes  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("move", nargs="?")
    ap.add_argument("--hurtbox", action="store_true",
                    help="instead: fit the fighter's hurtbox to its idle sprite (full height, ~30%% as wide)")
    ap.add_argument("--active", help="first-last active frame (0-based), e.g. 1-3")
    ap.add_argument("--limb", choices=["arm", "leg"], default="arm",
                    help="arm (default): only look above the waist; leg: anywhere (kicks)")
    ap.add_argument("--front", action="store_true",
                    help="only what sticks out IN FRONT counts (jabs, straight punches): a head or "
                         "hood poking above the hurtbox is ignored. Leave off for uppercuts")
    ap.add_argument("--pad", type=int, default=max(1, round(u(4))))
    ap.add_argument("--min-size", type=int, default=round(u(24)), help="smallest hitbox side in px")
    args = ap.parse_args()

    folder = find_fighter(args.fighter)
    jpath = folder / "fighter.json"
    raw = json.loads(jpath.read_text(encoding="utf-8"))
    if args.hurtbox:
        fw = raw.get("frame_size", [192, 192])[0]
        ax, ay = raw.get("anchor", [96, 184])
        idle = np.asarray(Image.open(folder / raw["animations"]["idle"]["file"]).convert("RGBA"))[:, :fw, 3] > 127
        ys, xs = np.nonzero(idle)
        h = ay - int(ys.min())
        w = max(4, round(0.3 * h))
        raw["hurtbox"] = [-w // 2, -h, w, h]
        jsonfmt.save(jpath, raw)
        recipes.record(folder, "auto_hitbox", "hurtbox", sys.argv[1:])
        print(f"hurtbox {raw['hurtbox']} (idle sprite is {h}px tall)")
        return
    if not args.move:
        sys.exit("give a move name, or --hurtbox")
    m = raw["moves"].get(args.move)
    if m is None:
        sys.exit(f"no move '{args.move}'")
    anim = raw["animations"][m["animation"]]
    if args.active:
        a0, a1 = (int(v) for v in args.active.split("-"))
        m["active"] = [a0, a1]
    a0, a1 = m.get("active", [1, 1])
    fw, fh = raw.get("frame_size", [192, 192])
    ax, ay = raw.get("anchor", [96, 184])
    hx, hy, hw, hh = raw.get("hurtbox", [-24, -140, 48, 140])
    sheet = np.asarray(Image.open(folder / anim["file"]).convert("RGBA"))[..., 3] > 127

    pts = []
    for i in range(a0, a1 + 1):
        f = sheet[:, i * fw:(i + 1) * fw]
        ys, xs = np.nonzero(f)
        lx, ly = xs - ax, ys - ay                       # relative to the feet, facing right
        front = lx > hx + hw
        if args.limb == "arm":
            front &= ly < hy * 0.45                     # above the waist: ignore the front foot of the stance
        outside = front if args.front else front | (ly < hy)   # in front of (or above) the body
        pts.append(np.stack([lx[outside], ly[outside]], 1))
    pts = np.concatenate(pts) if pts else np.zeros((0, 2))
    if len(pts) < 10:
        sys.exit("nothing sticks out of the hurtbox in those frames - set the hitbox in the viewer instead")
    # ignore a few stray pixels: use the 2nd-98th percentile box
    x0, y0 = np.percentile(pts, 2, axis=0)
    x1, y1 = np.percentile(pts, 98, axis=0)
    x0, y0, x1, y1 = int(x0) - args.pad, int(y0) - args.pad, int(x1) + args.pad, int(y1) + args.pad
    w, h = max(args.min_size, x1 - x0), max(args.min_size, y1 - y0)
    m["hitbox"] = [x0, y0, w, h]
    jsonfmt.save(jpath, raw)
    recipes.record(folder, "auto_hitbox", args.move, sys.argv[1:])
    print(f"{args.move}: hitbox {m['hitbox']} on frames {m['active']}")


if __name__ == "__main__":
    main()
