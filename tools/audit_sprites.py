"""Sprite quality audit: checks every frame against the pixel-art rules and
marks the problem pixels in a zoomed image, so you know exactly what to fix.

    python tools/audit_sprites.py hero              # every animation of a fighter
    python tools/audit_sprites.py hero walk punch   # some animations
    python tools/audit_sprites.py --all             # every fighter
    python tools/audit_sprites.py hero walk --approve

Checks (FAIL = must fix, WARN = look at it):
  palette   FAIL  colours that aren't in the fighter's locked palette.json
  alpha     FAIL  half-transparent pixels (pixel art is fully on or off)
  clipped   FAIL  the sprite touches the frame edge (part of it is cut off)
  halo      FAIL  light pixels on the silhouette edge, diagonal corners included
  lone      WARN  pixels unlike all 8 neighbours (noise)
  specks    FAIL  little pixel groups floating free of the body
  spurs     FAIL  outline pixels sticking out of the silhouette (attached by one side or only
                  a corner), and pixels attached only diagonally: the "spikes" a soft edge leaves.
                  2x sprites are checked on their drawn pixels (2x2 blocks)
  ground    WARN  feet not on the anchor line (ground animations only)
  scale     WARN  head size differs >12% from the idle (sheets mixed at wrong size)
  flicker   WARN  pixels that changed since the previous frame although that body part
                  didn't move (hair strands, folds): Nano redrawing details. Viewer: C

Marked pixels in art_guides/<fighter>/audit_<animation>.png:
  magenta = palette, red = specks / clipped, cyan = halo, yellow = lone, orange = flicker

--approve sets the animation's "status" to "approved" in fighter.json (only
if it has no FAIL). Every new import resets it to "draft"; the viewer and the
game's F1 overlay show the status.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import jsonfmt  # noqa: E402
from engine.settings import CONTENT, GUIDES  # noqa: E402
import pixelart  # noqa: E402
from import_sprites import head_width  # noqa: E402

AIR = {"jump", "jump_kick", "knockdown", "dodge"}  # not expected to stand on the ground line
COLORS = {"palette": (255, 0, 255), "specks": (255, 40, 40), "clipped": (255, 40, 40),
          "halo": (0, 230, 255), "lone": (255, 230, 0), "spurs": (255, 60, 60), "flicker": (255, 140, 0)}


def audit_frame(f: np.ndarray, pal, ref_head, anchor, ground: bool):
    """f: RGBA uint8 frame. Returns {check: (count, mask or None)}."""
    a = f[..., 3]
    solid = a > 0
    res = {}
    if not solid.any():
        return {"empty": (1, None)}
    res["alpha"] = (int(((a > 0) & (a < 255)).sum()), None)
    ff = f.astype(np.float32) / 255
    if pal is not None:
        px = ff[solid][:, :3]
        d = pixelart._weighted_dist2(px, pal).min(1)
        off = np.zeros_like(solid)
        off[solid] = d > 1e-4
        res["palette"] = (int(off.sum()), off)
        # lone pixels (same rule as the importer's despeckle)
        g = ff.copy()
        before = g.copy()
        pixelart.despeckle(g, pal)
        lone = (np.abs(g - before).sum(-1) > 1e-6)
        res["lone"] = (int(lone.sum()), lone)
        oc = pixelart.outline_color(pal)
    else:
        oc = None
    edge = solid & ~pixelart.touches_all8(solid, straight_only=True)
    corner = solid & ~pixelart.touches_all8(solid)   # diagonal stair-steps too
    lum = ff[..., 0] * 0.299 + ff[..., 1] * 0.587 + ff[..., 2] * 0.114
    halo = (edge & (lum > 0.3)) | (corner & (lum > 0.45))
    res["halo"] = (int(halo.sum()), halo)
    labels, n = ndimage.label(solid, structure=np.ones((3, 3)))
    if n > 1:
        sizes = ndimage.sum(solid, labels, range(1, n + 1))
        big = int(np.argmax(sizes)) + 1
        specks = solid & (labels != big) & np.isin(labels, 1 + np.nonzero(sizes < 12)[0])
    else:
        specks = np.zeros_like(solid)
    res["specks"] = (int(specks.sum()), specks)
    # spurs, judged on the drawn pixels: an exact 2x sprite is checked at half size
    sc = 2 if (solid.shape[0] % 2 == 0 and solid.shape[1] % 2 == 0
               and np.array_equal(np.repeat(np.repeat(ff[::2, ::2], 2, 0), 2, 1), ff)) else 1
    sa, sl = solid[::sc, ::sc], lum[::sc, ::sc]
    nbm = lambda m, dy, dx: np.pad(m, 1)[1 + dy:1 + dy + m.shape[0], 1 + dx:1 + dx + m.shape[1]]  # noqa: E731
    n4 = nbm(sa, -1, 0).astype(int) + nbm(sa, 1, 0) + nbm(sa, 0, -1) + nbm(sa, 0, 1)
    n8 = n4 + nbm(sa, -1, -1) + nbm(sa, -1, 1) + nbm(sa, 1, -1) + nbm(sa, 1, 1)
    sp = (sa & (sl < 0.13) & ((n4 <= 1) | (n8 <= 2))) | (sa & (n4 == 0))
    spurs = np.repeat(np.repeat(sp, sc, 0), sc, 1)[:solid.shape[0], :solid.shape[1]]
    res["spurs"] = (int(sp.sum()), spurs)
    border = np.zeros_like(solid)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    clipped = solid & border
    res["clipped"] = (int(clipped.sum()), clipped)
    ys, xs = np.nonzero(solid)
    if ground:
        res["ground"] = (abs(int(ys.max()) - anchor[1]), None)
    if ref_head:
        hw = head_width(solid)
        drift = abs(hw - ref_head) / ref_head
        res["scale"] = (round(drift * 100), None)
    return res


SEVERITY = {"palette": "FAIL", "alpha": "FAIL", "clipped": "FAIL", "empty": "FAIL",
            "halo": "FAIL", "lone": "WARN", "specks": "FAIL", "spurs": "FAIL", "ground": "WARN", "scale": "WARN",
            "flicker": "WARN"}
LIMITS = {"halo": 2, "lone": 3, "ground": 1, "scale": 12, "flicker": 40}   # allowed amounts before it counts


def audit_animation(folder: Path, raw: dict, name: str, write_image=True):
    a = raw["animations"][name]
    fw, fh = raw.get("frame_size", [192, 192])
    anchor = raw.get("anchor", [fw // 2, fh - 8])
    path = folder / a["file"]
    if not path.exists():
        return {"missing": "FAIL"}, []
    sheet = np.asarray(Image.open(path).convert("RGBA"))
    pal = pixelart.load_palette(folder)
    idle = raw["animations"].get("idle")
    ref_head = None
    if idle and name != "idle" and (folder / idle["file"]).exists():
        im = np.asarray(Image.open(folder / idle["file"]).convert("RGBA"))[:, :fw, 3] > 0
        ref_head = head_width(im)
    if a.get("motion"):  # procedural stand-in that reuses another pose: only basic checks
        ref_head = None
    ground = name not in AIR and not a.get("motion")
    frames = [sheet[:, i * fw:(i + 1) * fw] for i in range(min(a["frames"], sheet.shape[1] // fw))]
    per_frame = [audit_frame(f, pal, ref_head, anchor, ground) for f in frames]
    # flicker: compare each frame with the one before it (the last one, for loops)
    if len(frames) > 1 and not a.get("motion"):
        for i, f in enumerate(frames):
            if i == 0 and not a.get("loop", name in ("idle", "walk", "run")):
                continue
            prev = frames[i - 1]
            if np.array_equal(prev, f):
                continue
            m, _ = pixelart.frame_changes(np.ascontiguousarray(prev), np.ascontiguousarray(f))
            per_frame[i]["flicker"] = (int(m.sum()), m)
    verdicts = {}
    for check in SEVERITY:
        worst = max((r.get(check, (0, None))[0] for r in per_frame), default=0)
        if worst > LIMITS.get(check, 0):
            bad = [i + 1 for i, r in enumerate(per_frame) if r.get(check, (0, None))[0] > LIMITS.get(check, 0)]
            verdicts[check] = (SEVERITY[check], worst, bad)
    if write_image:
        z = 4
        img = Image.new("RGBA", (fw * len(frames) * z, fh * z), (60, 58, 72, 255))
        for i, (f, r) in enumerate(zip(frames, per_frame)):
            fi = Image.fromarray(np.ascontiguousarray(f)).resize((fw * z, fh * z), Image.NEAREST)
            img.alpha_composite(fi, (i * fw * z, 0))
            d = ImageDraw.Draw(img)
            for check, col in COLORS.items():
                cnt, mask = r.get(check, (0, None))
                if mask is None or not cnt:
                    continue
                for y, x in zip(*np.nonzero(mask)):
                    d.rectangle([i * fw * z + x * z, y * z, i * fw * z + x * z + z - 1, y * z + z - 1], outline=col)
            d.line([(i * fw * z, anchor[1] * z), ((i + 1) * fw * z - 1, anchor[1] * z)], fill=(0, 200, 0))
            d.rectangle([i * fw * z, 0, (i + 1) * fw * z - 1, fh * z - 1], outline=(90, 90, 110))
        out = GUIDES / folder.name / f"audit_{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
    return verdicts, per_frame


def describe(check, worst, frames):
    unit = {"scale": "% off", "ground": " px off"}.get(check, " px")
    return f"{check} {worst}{unit} (frame {', '.join(map(str, frames))})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter", nargs="?")
    ap.add_argument("animations", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--approve", action="store_true", help="mark the audited animations approved (if no FAIL)")
    args = ap.parse_args()
    folders = []
    for kind in ("characters", "enemies"):
        for f in sorted((CONTENT / kind).glob("*/")):
            if (f / "fighter.json").exists() and (args.all or f.name == args.fighter):
                folders.append(f)
    if not folders:
        sys.exit(__doc__)
    total_fail = 0
    for folder in folders:
        jpath = folder / "fighter.json"
        raw = json.loads(jpath.read_text(encoding="utf-8"))
        names = args.animations or list(raw["animations"])
        print(f"== {folder.name}" + ("" if (folder / pixelart.PALETTE_FILE).exists() else "   (no palette.json: palette checks skipped)"))
        changed = False
        for name in names:
            if name not in raw["animations"]:
                print(f"   {name:16s} ?? no such animation")
                continue
            verdicts, _ = audit_animation(folder, raw, name)
            fails = [describe(c, w, fr) for c, (s, w, fr) in verdicts.items() if s == "FAIL"]
            warns = [describe(c, w, fr) for c, (s, w, fr) in verdicts.items() if s == "WARN"]
            status = raw["animations"][name].get("status", "draft")
            verdict = "FAIL" if fails else ("WARN" if warns else "PASS")
            total_fail += bool(fails)
            if args.approve:
                if fails:
                    print(f"   {name:16s} not approved: has FAIL")
                else:
                    raw["animations"][name]["status"] = status = "approved"
                    changed = True
            print(f"   {name:16s} {verdict:4s}  [{status}]  " + "; ".join(fails + warns))
        if changed:
            jsonfmt.save(jpath, raw)
        print(f"   marked images: {GUIDES / folder.name}/audit_<animation>.png")
    sys.exit(1 if total_fail else 0)


if __name__ == "__main__":
    main()
