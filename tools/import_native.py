"""Native-grid import: an AI sprite sheet becomes pixel art on its OWN pixel grid, shown at 2x.

    python tools/import_native.py raw/ally-art/roxy-combat-idle-green.png ally_native idle \\
        --durations 160,160,160,160,160,160 --stabilize loop --lock-below 75 --face own

Why: Codex/Nano draw pixel art with ~5.7 image pixels per drawn pixel. Sampling exactly one
sprite pixel per drawn pixel (and doubling) keeps the reference's lines and staircases;
any in-between scale (the old 2.22) turns them into uneven 2-3 px blocks.

Steps, all on the native grid (1 px = 1 drawn pixel):
  1. key the green, split the poses (--order picks and orders them, 1-based)
  2. every cell: median colour of its middle, its material (hood, hair, skin, jacket, jeans,
     shoes, soles) -> nearest shade of THAT material's ramp (palette.json / color_rules.json,
     built from the reference with --build-palette); darkest cells -> outline shades;
     silhouette closed with the outline; loose slivers and 1-px sheet lines dropped
  3. --face own: the face at half-cell detail (2x2 sub-pixels per drawn pixel)
  4. poses placed in half-size frames (--align feet|body|head|back, like import_sprites)
  5. despeckle (single-pixel tone dots -> their surroundings; jacket, face, lines kept)
  6. --stabilize loop|chain|first, --lock-below ROW (one consensus part below a native row)
  7. despeckle again, x2, saved through the edit layer (hand edits stay on top), recorded
     as a recipe step so rebuild_art.py repeats it

Size guard: the head width in drawn pixels is printed (the head is the same size in every
pose, unlike the height of a crouch or a jump), with a warning outside --expect (default 19-24
for Ally): a sheet drawn at another density would come out bigger or smaller than the rest.

    python tools/import_native.py --build-palette ally_native raw/ally-art/roxy-combat-idle-green.png ...
        builds the fighter's reference palette (per-material shades) from these sheets.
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

from engine import jsonfmt  # noqa: E402
from engine.settings import ROOT  # noqa: E402
import editlayer  # noqa: E402
import pixelart  # noqa: E402
import recipes  # noqa: E402
import refine_import as ri  # noqa: E402
import sprite_score as ss  # noqa: E402
from import_sprites import (clean_specks, despill_edges, detect_frames, feet_x, find_fighter,  # noqa: E402
                            head_center_x, remove_background)


def load_poses(sheet):
    src = np.asarray(Image.open(sheet).convert("RGBA")).astype(np.float32) / 255
    k, bg = remove_background(src, None, 0.25, despill=False)
    k[..., 3] = clean_specks(k[..., 3])
    if bg is not None:
        k = despill_edges(k, bg)
    out = []
    for (r0, r1, c0, c1), own in detect_frames(k[..., 3], None):
        c = k[r0:r1, c0:c1].copy()
        if own is not None:
            c[..., 3] *= own
        out.append(c)
    return out


def ramps_of(folder):
    rules = json.loads((folder / "color_rules.json").read_text(encoding="utf-8"))
    unhex = lambda s: [int(s[i:i + 2], 16) / 255 for i in (1, 3, 5)]  # noqa: E731
    r = {m: np.array([unhex(c) for c in cs]) for m, cs in rules["materials"].items() if cs}
    r["outline"] = np.array([unhex(c) for c in rules["everywhere"]])
    for m in r:
        r[m] = r[m][np.argsort(r[m] @ ss.LUM)]
    return r


def build_palette(fighter, sheets):
    """Per-material shade ramps from the reference sheets; written to palette.json and the
    material lists of color_rules.json. Materials are recognised with the fighter's current
    palette and color_rules.json, so run it on a fighter whose lists are right."""
    folder = find_fighter(fighter)
    ss.mm_folder = folder
    mm = ss.MaterialModel(folder)
    crops = []
    for s in sheets:
        for c in load_poses(ROOT / s if not Path(s).is_absolute() else Path(s)):
            if c.shape[0] > 60:
                crops.append((c, pixelart.detect_pixel_size(c)))
    ramps = ri.reference_palette(crops, mm)
    hx = lambda c: "#%02x%02x%02x" % tuple((np.clip(c, 0, 1) * 255 + 0.5).astype(int))  # noqa: E731
    pal = json.loads((folder / "palette.json").read_text(encoding="utf-8"))
    pal["colors"] = [[int(v * 255 + 0.5) for v in np.clip(c, 0, 1)] for r in ramps.values() for c in r]
    pal["_comment"] = ("Reference palette: shades per material from the reference sheets "
                       "(tools/import_native.py --build-palette).")
    jsonfmt.save(folder / "palette.json", pal)
    rules = json.loads((folder / "color_rules.json").read_text(encoding="utf-8"))
    rules["everywhere"] = [hx(c) for c in ramps["outline"]]
    rules["materials"] = {m: [hx(c) for c in r] for m, r in ramps.items() if m != "outline"}
    jsonfmt.save(folder / "color_rules.json", rules)
    for m, r in ramps.items():
        print(f"  {m:8s} " + " ".join(hx(c) for c in r))


def native_pose(crop, g, mm, ramps, face):
    """One pose at 2x: ramps-mapped body, optional half-cell face pasted on."""
    body = ri.native_pose_ramps(crop, g, mm, ramps, scale=2)
    if face == "own":
        src, fmask = ri.native_pose(crop, g, mm, face_detail=True, return_face=True)
        # the half-cell face uses palette colours: bring them onto the material ramps too
        src = src.copy()
        lab = mm.label(mm.palette_index(src[..., :3].astype(np.float32) / 255, src[..., 3] > 0), radius=4)
        for mi, m in enumerate(mm.names):
            sel = fmask & (lab == mi) & (src[..., 3] > 0)
            if sel.any() and m in ramps:
                px = src[sel][:, :3].astype(np.float32) / 255
                cand = np.concatenate([ramps[m], ramps["outline"]])
                d = (((px[:, None] - cand[None]) ** 2) * np.array([2.0, 4.0, 3.0])).sum(-1)
                src[sel, :3] = (cand[d.argmin(1)] * 255 + 0.5).astype(np.uint8)
        pad = 16                                    # room for the face search around the body
        canvas = np.zeros((body.shape[0] + 2 * pad, body.shape[1] + 2 * pad, 4), np.uint8)
        canvas[pad:-pad, pad:-pad] = body
        canvas, _ = ri.paste_face(canvas, src, fmask, mm)
        ys, xs = np.nonzero(canvas[..., 3] > 0)
        body = canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return body


def place(poses2x, fw, fh, anchor, align, folder, raw):
    """Poses (2x) into half-size frames, then the frames are native: positions are computed
    at native size so every pose lands on the 2x grid."""
    from import_sprites import placements
    nat = [p[::2, ::2] for p in poses2x]
    fw2, fh2, a2 = fw // 2, fh // 2, (anchor[0] // 2, anchor[1] // 2)
    rear_ref = None
    if align == "back":
        idle = raw["animations"].get("idle")
        if idle and (folder / idle["file"]).exists():
            m = np.asarray(Image.open(folder / idle["file"]).convert("RGBA"))[::2, :fw:2, 3] > 127
            rear_ref = pixelart.rear_foot_x(m) - a2[0]
        else:
            align = "feet"
    air_h = max(p.shape[0] for p in nat) if align == "head" else None
    pos = placements([p.astype(np.float32) / 255 for p in nat], a2, align, air_h, rear_ref)
    frames = []
    for p, (ox, oy) in zip(nat, pos):
        cell = np.zeros((fh2, fw2, 4), np.uint8)
        h, w = p.shape[:2]
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(fw2, ox + w), min(fh2, oy + h)
        cell[y0:y1, x0:x1] = p[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        frames.append(cell)
    # the face detail lives in 2x sub-pixels: put the 2x poses back at the same spots
    out = []
    for p2, (ox, oy) in zip(poses2x, pos):
        cell = np.zeros((fh, fw, 4), np.uint8)
        h, w = p2.shape[:2]
        X, Y = ox * 2, oy * 2
        x0, y0 = max(0, X), max(0, Y)
        x1, y1 = min(fw, X + w), min(fh, Y + h)
        cell[y0:y1, x0:x1] = p2[y0 - Y:y1 - Y, x0 - X:x1 - X]
        out.append(cell)
    return frames, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", nargs="?")
    ap.add_argument("fighter", nargs="?")
    ap.add_argument("animation", nargs="?")
    ap.add_argument("--build-palette", nargs="+", metavar=("FIGHTER", "SHEET"),
                    help="build the fighter's reference palette from these sheets")
    ap.add_argument("--order", help="poses to use, in order (1-based), e.g. 1,2,3,6")
    ap.add_argument("--align", default="feet", choices=["feet", "center", "head", "back", "body"])
    ap.add_argument("--durations", help="ms per frame, comma separated")
    ap.add_argument("--fps", type=float, default=12)
    ap.add_argument("--once", action="store_true", help="not a loop (attacks)")
    ap.add_argument("--stabilize", choices=["loop", "chain", "first"])
    ap.add_argument("--lock-below", type=int, help="native row: everything below is one shared part")
    ap.add_argument("--face", choices=["own", "none"], default="none")
    ap.add_argument("--no-despeckle", action="store_true")
    ap.add_argument("--expect", default="19-24", help="expected head width in drawn pixels (size guard)")
    args = ap.parse_args()
    if args.build_palette:
        build_palette(args.build_palette[0], args.build_palette[1:])
        return
    if not (args.sheet and args.fighter and args.animation):
        sys.exit(__doc__)
    folder = find_fighter(args.fighter)
    ss.mm_folder = folder
    mm = ss.MaterialModel(folder)
    ramps = ramps_of(folder)
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    fw, fh = raw["frame_size"]
    anchor = raw.get("anchor", [fw // 2, fh - 8])
    sheet = ROOT / args.sheet if not Path(args.sheet).is_absolute() else Path(args.sheet)
    crops = load_poses(sheet)
    order = [int(v) - 1 for v in args.order.split(",")] if args.order else list(range(len(crops)))
    crops = [crops[i] for i in order]
    gs = [pixelart.detect_pixel_size(c) for c in crops]
    g = float(np.median(gs))
    poses = [native_pose(c, g, mm, ramps, args.face) for c in crops]
    from import_sprites import head_width
    heads = [int(head_width(p[::2, ::2, 3] > 0)) for p in poses]
    lo, hi = (int(v) for v in args.expect.split("-"))
    head = int(np.median(heads))
    print(f"{sheet.name}: {len(poses)} poses, drawn pixel {g:.2f} source px, head width {heads} drawn px")
    if not lo <= head <= hi:
        print(f"!! size guard: the head is {head} drawn px wide, expected {lo}-{hi}: this sheet is drawn at another "
              f"density, the figure will come out {'bigger' if head > hi else 'smaller'} than the rest")
    nat, big = place(poses, fw, fh, anchor, args.align, folder, raw)
    stats = {}
    levels = None
    if not args.no_despeckle:
        _, _, levels = ss.analyse_reference(sheet, mm)
        stats["despeckled"] = sum(ri.native_despeckle(f, mm, levels=levels, min_share=3) for f in nat)
    if args.stabilize and len(nat) > 1:
        fl = [f.astype(np.float32) / 255 for f in nat]
        stats["stabilized"] = pixelart.stabilize(fl, ref=args.stabilize)
        nat = [(np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8) for f in fl]
        for f in nat:
            f[..., 3] = np.where(f[..., 3] > 127, 255, 0)
    if args.lock_below and len(nat) > 1:
        import lock_region
        region = lock_region.consensus(nat, args.lock_below)
        region, *_ = lock_region.clean(region, nat[0][args.lock_below - 1])
        for f in nat:
            f[args.lock_below:] = region
    if levels is not None:
        stats["despeckled_final"] = sum(ri.native_despeckle(f, mm, levels=levels, min_share=3) for f in nat)
    # x2, and the half-cell face where the native frame still has the face there
    out = []
    for f, b in zip(nat, big):
        f2 = np.repeat(np.repeat(f, 2, 0), 2, 1)
        if args.face == "own":
            fm = ri.face_mask_2x(f2, mm) & (b[..., 3] > 0)
            f2[fm, :3] = b[fm, :3]
        out.append(f2)
    strip = np.concatenate(out, 1)
    print("  " + ", ".join(f"{k} {v}" for k, v in stats.items()))

    # save: fighter.json entry, PNG through the edit layer, recipe
    n = len(out)
    entry = raw["animations"].get(args.animation, {})
    entry.update({"file": f"{args.animation}.png", "frames": n, "status": "draft"})
    if args.durations:
        entry["durations"] = [int(v) for v in args.durations.split(",")]
        entry.pop("fps", None)
    else:
        entry["fps"] = args.fps
        entry.pop("durations", None)
    entry["loop"] = not args.once
    raw["animations"][args.animation] = entry
    jsonfmt.save(folder / "fighter.json", raw)
    path = folder / entry["file"]
    if path.exists():
        bdir = folder / "_backup"
        bdir.mkdir(exist_ok=True)
        shutil.copy2(path, bdir / f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
    edits = editlayer.capture(folder, path.name) if path.exists() else None
    final, note = editlayer.after_import(folder, path.name, np.ascontiguousarray(strip), edits)
    Image.fromarray(final, "RGBA").save(path)
    if note:
        print("  " + note)
    recipes.record(folder, "import_native", args.animation, sys.argv[1:])
    print(f"wrote {path} ({n} frames, recipe recorded)")


if __name__ == "__main__":
    main()
