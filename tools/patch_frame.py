"""Copy a region (e.g. a sharp face) from one frame of an animation onto another.

    python tools/patch_frame.py hero idle --from 1 --to 2 --region 60,30,66,48
    python tools/patch_frame.py hero idle --from 1 --to 2 --region 60,30,66,48 --dry-run

Frames are numbered from 1, as in the viewer. --region is x,y,w,h inside one
frame (the frame's top-left is 0,0). The patch is auto-aligned: it's shifted up
to --search px to wherever it matches the target frame best, so a head that
sits 1px lower in the target frame still lines up. The old PNG goes to _backup/,
and a before/after preview goes to art_guides/<fighter>/<animation>_patch.png.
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
from import_sprites import find_fighter  # noqa: E402
import pixelart  # noqa: E402
import recipes  # noqa: E402


def auto_head_region(frame: np.ndarray, ref_h: float, fw: int):
    """Find the head in a frame: the top ~20% of a standing figure, as wide as
    the rows just below the top of the hair/hood (that skips raised fists)."""
    m = frame[..., 3] > 127
    ys, xs = np.nonzero(m)
    top = int(ys.min())
    band = m[top + round(0.04 * ref_h): top + round(0.16 * ref_h)]
    cols = np.nonzero(band.any(0))[0]
    pad = max(1, round(0.02 * ref_h))
    x0, x1 = max(0, int(cols.min()) - pad), min(fw, int(cols.max()) + 1 + pad)
    return x0, max(0, top - 1), x1 - x0, round(0.2 * ref_h) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("animation")
    ap.add_argument("--from", dest="src", help="frame to copy from (1-based), or ANIMATION:FRAME to take it "
                    "from another animation, e.g. walk:4")
    ap.add_argument("--part", choices=["face", "eyes", "nose", "mouth"],
                    help="copy one face part, as marked in the fighter's face_parts.json. The face is found "
                         "in the source frame by matching, so it can come from any animation")
    ap.add_argument("--from-image", help="take the head from a picture instead (e.g. a close-up portrait sheet)")
    ap.add_argument("--expression", help="take the face from the fighter's expression library "
                                         "(expressions/<name>.png, see tools/import_expressions.py)")
    ap.add_argument("--pose", type=int, default=1, help="with --from-image: which detected pose (1-based)")
    ap.add_argument("--to", dest="dst", type=int, nargs="+", required=True, help="frame(s) to patch (1-based)")
    ap.add_argument("--region", default="auto",
                    help="x,y,w,h inside the frame, or 'auto' to find the head in each target frame")
    ap.add_argument("--search", type=int, default=3, help="auto-align range in px (0 = off)")
    ap.add_argument("--scale", type=float, help="with --from-image: use this exact scale (1.0 for a game-size sprite) "
                                                "and only search the position - avoids resampling pixel art")
    ap.add_argument("--clear-top", type=float, default=None, metavar="FRACTION",
                    help="with --from-image: erase the old head in the top FRACTION of the region first, "
                         "so no old hair/outline peeks out around the new head (e.g. 0.7)")
    ap.add_argument("--follow-head", action="store_true",
                    help="with --from: move the copied part exactly as far as the top of the head moved "
                         "between the two frames, instead of snapping it to the best match. For eyes that "
                         "should keep the head's rhythm while the rest of the face stays as drawn")
    ap.add_argument("--save-as", metavar="NAME",
                    help="write the result as a new animation NAME (e.g. idle@smile, a mood variant the "
                         "game switches to) instead of changing this one")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    folder = find_fighter(args.fighter)
    if args.expression:
        face = folder / "expressions" / f"{args.expression}.png"
        if not face.exists():
            sys.exit(f"no expression '{args.expression}' (expected {face}) - see tools/import_expressions.py")
        # library faces are already sprite-sized: place them exactly, never resample
        args.from_image, args.pose = str(face), 1
        args.scale = args.scale or 1.0
        args.clear_top = 0.7 if args.clear_top is None else args.clear_top
    if args.clear_top is None:
        args.clear_top = 0.0
    if (args.src is None) == (args.from_image is None):
        sys.exit("give one of --from FRAME, --from-image IMAGE or --expression NAME")
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    src_anim = args.animation
    if args.src is not None:
        if ":" in str(args.src):
            src_anim, sf = args.src.split(":")
            args.src = int(sf)
        else:
            args.src = int(args.src)
        if src_anim not in raw["animations"]:
            sys.exit(f"no animation '{src_anim}'")
    anim = raw["animations"].get(args.animation)
    if anim is None:
        sys.exit(f"no animation '{args.animation}'")
    fw, fh = raw.get("frame_size", [192, 192])
    path = folder / anim["file"]
    # patch the import copy (without hand edits), not the final PNG: patching the final one
    # baked the hand edits into the new import copy, and the edit layer then lost them
    from editlayer import pristine_path
    pp = pristine_path(folder, anim["file"])
    sheet = np.asarray(Image.open(pp if pp.exists() else path).convert("RGBA")).copy()
    n = sheet.shape[1] // fw
    src_sheet = sheet if src_anim == args.animation else         np.asarray(Image.open(folder / raw["animations"][src_anim]["file"]).convert("RGBA")).copy()
    parts = None
    if args.part:
        pj = folder / "face_parts.json"
        if not pj.exists():
            sys.exit(f"--part needs {pj} (face parts marked on a reference frame)")
        parts = json.loads(pj.read_text(encoding="utf-8"))
        ref_anim, ref_i = parts["reference"].split(":")
        ref_sheet = np.asarray(Image.open(folder / raw["animations"][ref_anim]["file"]).convert("RGBA"))
        ref_frame = ref_sheet[:, (int(ref_i) - 1) * fw:int(ref_i) * fw]
        fx, fy, fw_, fh_ = parts["parts"]["face"]
        ref_face = ref_frame[fy:fy + fh_, fx:fx + fw_].astype(int)

        def find_face(frame, search=12):
            """offset (dx, dy) of the reference face inside `frame` (best colour match)."""
            best = None
            for dy in range(-search, search + 1):
                for dx in range(-search, search + 1):
                    y0, x0 = fy + dy, fx + dx
                    if y0 < 0 or x0 < 0 or y0 + fh_ > fh or x0 + fw_ > fw:
                        continue
                    c = frame[y0:y0 + fh_, x0:x0 + fw_].astype(int)
                    e = np.abs(c - ref_face).sum()
                    if best is None or e < best[0]:
                        best = (e, dx, dy)
            return best[1], best[2]
        args.region = ",".join(str(v) for v in parts["parts"][args.part])
    for f in ([args.src] if args.src and src_anim == args.animation else []) + args.dst:
        if not 1 <= f <= n:
            sys.exit(f"frame {f} doesn't exist ({n} frames)")
    ref_h = raw.get("sprite_import", {}).get("height") or raw.get("anchor", [0, fh])[1] * 0.8
    pal = pixelart.load_palette(folder)
    first = None
    for dst_i in args.dst:
        dst = sheet[:, (dst_i - 1) * fw:dst_i * fw]
        if args.region == "auto":
            x, y, w, h = auto_head_region(dst, ref_h, fw)
            print(f"frame {dst_i}: head region {x},{y},{w},{h}")
        else:
            x, y, w, h = (int(v) for v in args.region.split(","))
        if args.from_image:
            src = head_from_image(args.from_image, args.pose, dst, (x, y, w, h), args.scale)
        else:
            src = src_sheet[:, (args.src - 1) * fw:args.src * fw]
        sx_, sy_ = x, y
        if parts is not None:
            sdx, sdy = find_face(src)
            sx_, sy_ = x + sdx, y + sdy
            if not args.follow_head:
                tdx, tdy = find_face(dst)
                x, y = x + tdx, y + tdy
        patch = src[sy_:sy_ + h, sx_:sx_ + w]
        before = dst.copy()
        if args.from_image and args.clear_top > 0:
            dst = dst.copy()
            dst[y:y + int(h * args.clear_top), x:x + w] = 0
        if parts is not None and args.part != "face":
            # feature only: copy the strokes (lips, teeth, lashes), not the skin around them,
            # and paint the target's old strokes over with its own skin
            if args.follow_head:
                base = ref_frame
                def _top(f):
                    m = f[..., 3] > 0
                    return int(np.nonzero(m.any(1))[0][0])
                tx, ty = x, y + (_top(dst) - _top(base))
            else:
                tx, ty = x, y
            out = dst.copy()
            treg = out[ty:ty + h, tx:tx + w]
            def skin_of(reg):
                rgb = reg[..., :3].astype(int)
                m = (reg[..., 3] > 0) & (rgb[..., 0] > 170) & (rgb[..., 0] - rgb[..., 2] > 45) & (rgb[..., 1] > 100)
                return np.median(rgb[m], 0) if m.sum() >= 3 else None
            def feature(reg, skin):
                rgb = reg[..., :3].astype(int)
                d = np.abs(rgb - skin).sum(-1)
                return (reg[..., 3] > 0) & (d > 60)
            s_skin, t_skin = skin_of(patch), skin_of(treg)
            if s_skin is None or t_skin is None:
                print(f"frame {dst_i}: no skin found around the {args.part} - skipped")
                sheet[:, (dst_i - 1) * fw:dst_i * fw] = dst
                continue
            core = np.zeros(treg.shape[:2], bool)
            core[1:-1, 1:-1] = True
            old = feature(treg, t_skin) & core
            treg[old, :3] = t_skin.astype(np.uint8)
            new = feature(patch, s_skin)
            treg[new] = patch[new]
        elif args.follow_head and args.src:
            def head_top(f):
                m = f[..., 3] > 0
                rows = np.nonzero(m.any(1))[0]
                top = rows[0]
                cols = np.nonzero(m[top:top + 8].any(0))[0]
                return top, (cols.min() + cols.max()) / 2
            base = ref_frame if parts is not None else src
            (sy, sx), (ty, tx) = head_top(base), head_top(dst)
            dy, dx = int(ty - sy), int(round(tx - sx))
            print(f"frame {dst_i}: head moved {dx:+d},{dy:+d} - the patch moves with it")
            out = apply_patch(dst, patch, x + dx, y + dy, w, h, fw, fh, 0, clear=True)
        else:
            out = apply_patch(dst, patch, x, y, w, h, fw, fh, 0 if args.from_image else args.search,
                              clear=not args.from_image)
        if pal is not None:
            # keep the pixel-art rules: palette colours only, dark outline, no lone pixels
            f = out.astype(np.float32) / 255
            pixelart.map_to_palette([f], pal)
            pixelart.enforce_outline(f, pixelart.outline_color(pal))
            pixelart.despeckle(f, pal)
            out = (f * 255 + 0.5).astype(np.uint8)
        if first is None:
            first = (src, before, out, (x, y, w, h))
        sheet[:, (dst_i - 1) * fw:dst_i * fw] = out
    src, dst, out, (x, y, w, h) = first

    preview = GUIDES / args.fighter / f"{args.animation}_patch.png"
    preview.parent.mkdir(parents=True, exist_ok=True)
    k = 4
    cmp = Image.new("RGBA", (fw * 3 * k // 2 + 20, fh * k // 2), (120, 120, 130, 255))
    for i, img in enumerate((src, dst, out)):
        c = Image.fromarray(np.ascontiguousarray(img)).crop((max(0, x - 10), max(0, y - 10), x + w + 10, y + h + 10))
        cmp.alpha_composite(c.resize((c.width * k, c.height * k), Image.NEAREST), (i * (c.width * k + 10), 0))
    cmp = cmp.crop((0, 0, 3 * ((w + 20) * k + 10), (h + 20) * k))
    cmp.save(preview)
    print("preview (source | before | after):", preview)
    if args.dry_run:
        print("(dry run - nothing changed)")
        return

    if args.save_as:
        # a variant: a new animation with the same timing, written next to the original
        entry = dict(raw["animations"][args.animation])
        entry["file"] = f"{args.save_as}.png"
        entry["status"] = "draft"
        raw["animations"][args.save_as] = entry
        from engine import jsonfmt as _j
        _j.save(folder / "fighter.json", raw)
        path = folder / entry["file"]
        if not path.exists():
            Image.fromarray(sheet).save(path)   # so the edit layer has something to compare with
        args.animation = args.save_as
    bdir = folder / "_backup"
    bdir.mkdir(exist_ok=True)
    shutil.copy2(path, bdir / f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
    # the patch is a recorded step, so it becomes part of the import copy; hand edits stay on top
    import editlayer
    edits = editlayer.capture(folder, path.name)
    final, note = editlayer.after_import(folder, path.name, np.ascontiguousarray(sheet), edits)
    Image.fromarray(final, "RGBA").save(path)
    if note:
        print(note)
    if raw["animations"][args.animation].get("status") == "approved":
        from engine import jsonfmt
        raw["animations"][args.animation]["status"] = "draft"  # changed art needs a fresh audit
        jsonfmt.save(folder / "fighter.json", raw)
    key = f"{args.animation}:{','.join(map(str, args.dst))}" + (f":{args.part}" if args.part else "")
    recipes.record(folder, "patch_frame", key, sys.argv[1:])
    print(f"patched frame(s) {', '.join(map(str, args.dst))} of {path.name} (old version in _backup/, recipe recorded)")


def apply_patch(dst, patch, x, y, w, h, fw, fh, search, clear):
    """Paste `patch` onto a copy of `dst` at the best-matching shift near (x, y)."""
    best, bdx, bdy = None, 0, 0
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            ty, tx = y + dy, x + dx
            if ty < 0 or tx < 0 or ty + h > fh or tx + w > fw:
                continue
            err = np.abs(dst[ty:ty + h, tx:tx + w].astype(int) - patch.astype(int)).mean()
            if best is None or err < best:
                best, bdx, bdy = err, dx, dy
    if search:
        print(f"best alignment: shift {bdx:+d},{bdy:+d}")
    out = dst.copy()
    region = out[y + bdy:y + bdy + h, x + bdx:x + bdx + w]
    if clear:
        region[:] = 0                   # same-animation patch: the source has everything
    opaque = patch[..., 3] > 0
    region[opaque] = patch[opaque]
    return out


def head_from_image(image, pose, target, region, fixed_scale=None):
    """Scale and place a head from a (bigger) picture so its outline best matches
    the head inside `region` of the target frame. Returns a frame-sized RGBA array."""
    from import_sprites import clean_specks, detect_frames, remove_background, resize_rgba
    arr = np.asarray(Image.open(image).convert("RGBA")).astype(np.float32) / 255
    arr, _ = remove_background(arr, None, 0.25)
    arr[..., 3] = clean_specks(arr[..., 3])
    found = detect_frames(arr[..., 3], None)
    if not 1 <= pose <= len(found):
        sys.exit(f"--pose {pose}: only {len(found)} poses found in {image}")
    (r0, r1, c0, c1), own = found[pose - 1]
    src = arr[r0:r1, c0:c1].copy()
    src[..., 3] *= own

    x, y, w, h = region
    fh, fw = target.shape[:2]
    t_alpha = target[y:y + h, x:x + w, 3] > 127
    t_rgb = target[y:y + h, x:x + w, :3].astype(np.float32) / 255
    best = None
    # Try scales where the source pose would be between ~0.6x and ~3x the region's width:
    # covers big close-up portraits (scale far below 1) and game-size sprites (about 1).
    sw = src.shape[1]
    lo, hi = max(0.05, 0.5 * w / sw), min(3.0, 3.5 * w / sw)
    scales = [fixed_scale] if fixed_scale else np.geomspace(lo, hi, 140)
    for s in scales:
        cand = src.copy() if s == 1.0 else resize_rgba(src, float(s))
        cand[..., 3] = (cand[..., 3] >= 0.5)
        ch, cw = cand.shape[:2]
        if cw < w * 0.6 or cw > w * 2.5:
            continue
        # the candidate's top-centre goes near the region's top-centre, then we search around it
        for dy in range(-6, 7):
            for dx in range(-12, 13):
                py, px = y + dy, x + (w - cw) // 2 + dx
                canvas = np.zeros((h, w, 4), np.float32)
                sy0, sx0 = max(0, y - py), max(0, x - px)
                dy0, dx0 = max(0, py - y), max(0, px - x)
                hh = min(ch - sy0, h - dy0)
                ww = min(cw - sx0, w - dx0)
                if hh <= 0 or ww <= 0:
                    continue
                canvas[dy0:dy0 + hh, dx0:dx0 + ww] = cand[sy0:sy0 + hh, sx0:sx0 + ww]
                c_alpha = canvas[..., 3] > 0.5
                shape_err = (c_alpha ^ t_alpha).mean()
                both = c_alpha & t_alpha
                color_err = np.abs(canvas[..., :3] - t_rgb).sum(-1)[both].mean() if both.any() else 1
                err = shape_err * 3 + color_err * 0.3
                if best is None or err < best[0]:
                    best = (err, float(s), py, px)
    if best is None:
        sys.exit("couldn't fit the head - try a bigger --region around the head")
    err, s, py, px = best
    print(f"fitted head: scale {s:.3f}, outline mismatch {err:.3f}")
    cand = src.copy() if s == 1.0 else resize_rgba(src, s)
    cand[..., 3] = (cand[..., 3] >= 0.5)
    out = np.zeros((fh, fw, 4), np.uint8)
    ch, cw = cand.shape[:2]
    y0, x0 = max(0, py), max(0, px)
    y1, x1 = min(fh, py + ch), min(fw, px + cw)
    out[y0:y1, x0:x1] = (cand[y0 - py:y1 - py, x0 - px:x1 - px] * 255 + 0.5).astype(np.uint8)
    return out


if __name__ == "__main__":
    main()
