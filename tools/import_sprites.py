"""Turn a raw AI-generated (or hand-drawn) sprite sheet into a game-ready strip.

    python tools/import_sprites.py raw/hero_walk.png hero walk --frames 6
    python tools/import_sprites.py raw/hero_idle.jpg hero idle --frames 4 --height 150

What it does:
  1. Removes the flat background color (auto-detected from the image border, or
     --bg "#00ff00"). Green/magenta fringes on the edges are cleaned up.
  2. Finds each pose: poses in a row (or several rows) separated by empty space.
     --frames N checks that N poses were found, and merges pieces to reach N.
     If the poses touch, use --grid 6x1 to cut the sheet into equal cells.
  3. Scales every pose by the SAME factor so the tallest pose is --height px
     (--native: no resizing at all, every pose keeps its true pixel size).
     The default comes from fighter.json "sprite_import" (set by idle/walk).
  4. Puts every pose's feet on the fighter's anchor point so nothing jitters.
  5. Optional: --colors 48 reduces the palette for a cleaner pixel-art look.
  6. Writes <animation>.png into the fighter's folder (the old one goes to
     _backup/), updates fighter.json and writes a preview to art_guides/.

Then check it with:  python tools/viewer.py <fighter>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import jsonfmt  # noqa: E402
import editlayer  # noqa: E402
import pixelart  # noqa: E402
import recipes  # noqa: E402
from engine.settings import CONTENT, GUIDES  # noqa: E402

LOOPING = {"idle", "walk", "run"}
DEFAULT_FPS = {"idle": 6, "walk": 10, "run": 12, "jump": 4, "hurt": 8, "knockdown": 10, "getup": 6}


def find_fighter(fid: str) -> Path:
    for kind in ("characters", "enemies"):
        p = CONTENT / kind / fid
        if (p / "fighter.json").exists():
            return p
    sys.exit(f"No fighter '{fid}' in content/characters or content/enemies "
             f"(create one with: python tools/new_fighter.py character {fid})")


# ----------------------------------------------------------------------------- background removal

def parse_color(s: str) -> np.ndarray:
    s = s.lstrip("#")
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def remove_background(arr: np.ndarray, bg: np.ndarray | None, tol: float, despill: bool = True):
    """arr: HxWx4 floats 0..1. Returns (arr with alpha, bg color used or None).
    despill=False keeps the key colour's tint on edge pixels (call despill_edges later)."""
    rgb, a = arr[..., :3], arr[..., 3]
    if (a < 0.95).mean() > 0.05:
        return arr, None  # already has transparency
    if bg is None:
        b = 4
        border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                                 rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
        bg = np.median(border, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(-1))
    lo, hi = tol * 0.6, tol * 1.3
    alpha = np.clip((dist - lo) / (hi - lo), 0, 1)

    # Only remove background that is really background: regions connected to the
    # image border, or big enclosed gaps (between an arm and the body). Small
    # background-coloured patches INSIDE a figure are art - e.g. light skin on a
    # light grey background - and must not become holes.
    from scipy import ndimage
    near_bg = alpha < 1
    labels, n = ndimage.label(near_bg)
    if n:
        H, W = near_bg.shape
        sizes = ndimage.sum(near_bg, labels, range(1, n + 1))
        border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        is_bg = np.zeros(n + 1, bool)
        is_bg[1:] = sizes >= 0.002 * H * W          # big enclosed gaps
        # smaller enclosed pockets that are almost exactly the background colour
        # (a gap between the legs) are background too; art is never that flat
        mean_d = ndimage.mean(dist, labels, range(1, n + 1))
        keyed_colour = bg.max() - bg.min() > 0.4   # green / magenta screen, not white or grey
        # enclosed pockets of the key colour are background. A saturated key colour never
        # occurs in the character, so any clearly keyed pocket goes; on white/grey only
        # flat pockets do, and only thick ones (soles and eye whites are thin strips)
        pocket = (sizes >= 30) & (mean_d < 0.15) if keyed_colour else (sizes >= 150) & (mean_d < 0.035)
        for i in np.nonzero(pocket)[0] if not keyed_colour else []:
            # a gap between the legs is thick; a white sole or eye is a thin strip: keep those
            if not ndimage.binary_erosion(labels == i + 1, iterations=5).any():
                pocket[i] = False
        is_bg[1:] |= pocket
        is_bg[border] = True
        is_bg[0] = False
        keep = near_bg & ~is_bg[labels]              # small interior patches: keep fully opaque
        alpha = np.where(keep, 1.0, alpha)

    out = np.concatenate([rgb, (alpha * a)[..., None]], -1)
    if despill:
        out = despill_edges(out, bg)
    return out, bg


def despill_edges(out: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Pixels near the background lose the key colour's tint (green fringe -> neutral)."""
    rgb, alpha = out[..., :3], out[..., 3]
    spill = [i for i in range(3) if bg[i] > 0.6]
    other = [i for i in range(3) if bg[i] < 0.4]
    if spill and other:
        edge = (alpha < 1) | _dilate(alpha < 0.5, 4)  # JPEG blurs the green a few px into the outline
        amount = np.clip(rgb[..., spill].min(-1) - rgb[..., other].max(-1), 0, None) * edge
        rgb = rgb.copy()
        for c in spill:
            rgb[..., c] -= amount
    return np.concatenate([rgb, alpha[..., None]], -1)


def remove_shadow(crop: np.ndarray, band: float = 0.15, bg: np.ndarray | None = None) -> int:
    """Remove the ground shadow under the feet (in place). On white/grey sheets:
    grey pixels in the bottom band that connect to the empty background. On a
    coloured key (green): any pixel tinted with the key colour that connects to it.
    Dark outlines, white soles and coloured shoes stay."""
    from scipy import ndimage
    rgb, a = crop[..., :3], crop[..., 3]
    H = crop.shape[0]
    sat = rgb.max(-1) - rgb.min(-1)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    keyed_colour = bg is not None and bg.max() - bg.min() > 0.4
    if keyed_colour:
        # on a coloured key the shadow is a darker shade of the key colour (dark green).
        # The character has none of the key colour, so a tinted pixel touching the
        # outside is background or shadow wherever it is (e.g. trapped between the legs).
        # Grey there is art (soles), so the grey rule below is not used.
        k = int(np.argmax(bg))
        others = [c for c in range(3) if c != k]
        tint = rgb[..., k] - rgb[..., others].max(-1)
        cand = (a > 0.5) & (tint > 0.06) & (lum < 0.75)
    else:
        cand = (a > 0.5) & (sat < 0.07) & (lum > 0.22) & (lum < 0.6)   # not the light grey sole edges
        cand[: int(H * (1 - band))] = False
    empty = _dilate(a <= 0.5, 1)
    labels, n = ndimage.label(cand)
    if not n:
        return 0
    touching = np.unique(labels[empty & cand])
    kill = np.isin(labels, touching[touching > 0])
    # background left enclosed between the legs by the shadow is now open: remove it too
    bgish = (a > 0.5) & (sat < 0.06) & (lum > 0.88) & ~kill & (not keyed_colour)
    bl, bn = ndimage.label(bgish)
    if bn:
        near = _dilate(kill, 1) & bgish
        for i in np.unique(bl[near]):
            region = bl == i
            if i and ndimage.binary_erosion(region, iterations=5).any():  # thick: a gap, not a sole
                kill |= region
    crop[..., 3][kill] = 0
    return int(kill.sum())


# ----------------------------------------------------------------------------- frame detection

def _tight(m: np.ndarray, r0, r1, c0, c1):
    sub = m[r0:r1, c0:c1]
    ys, xs = np.nonzero(sub)
    if ys.size == 0:
        return None
    return [r0 + ys.min(), r0 + ys.max() + 1, c0 + xs.min(), c0 + xs.max() + 1]


def clean_specks(alpha: np.ndarray) -> np.ndarray:
    """Drop small stray blobs (watermarks, noise, stray pixels). Pieces close to a
    pose (a detached hand, hair strand) are kept because they get joined first."""
    from scipy import ndimage
    m = alpha > 0.5
    r = max(1, int(min(m.shape) * 0.006))
    joined = ndimage.binary_dilation(m, iterations=r)
    labels, n = ndimage.label(joined)
    if n <= 1:
        return alpha
    sizes = ndimage.sum(m, labels, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= 0.03 * sizes.max()
    dropped = int((~keep[1:]).sum())
    if dropped:
        print(f"removed {dropped} small stray blob(s)")
    return alpha * keep[labels]


def detect_frames(alpha: np.ndarray, expected: int | None):
    """Find poses as separate connected shapes. This works even when poses
    overlap horizontally (a boot under the next pose), as long as they don't
    actually touch; touching poses are split at their thinnest column."""
    from scipy import ndimage
    m = alpha > 0.5
    H, W = m.shape
    r = max(1, int(min(H, W) * 0.002))  # join tiny gaps inside one pose (detached fingers, hair)
    labels, n = ndimage.label(ndimage.binary_dilation(m, iterations=r))
    if not n:
        return []
    sizes = ndimage.sum(m, labels, range(1, n + 1))
    objs = ndimage.find_objects(labels)
    # each pose = its bounding box + a mask of only its own pixels
    poses = []
    for i in range(n):
        if sizes[i] < 0.15 * sizes.max():
            continue
        sl = objs[i]
        own = (labels[sl] == i + 1) & m[sl]
        poses.append([sl[0].start, sl[1].start, own])

    def width(p):
        return p[2].shape[1]

    # Poses that touch (boot against boot) come out as one wide blob: split it at its thinnest column.
    typical = sorted(width(p) for p in poses)[len(poses) // 2] if len(poses) > 2 else H * 0.5
    for _ in range(50):
        # Only split when we know how many poses there should be: a wide pose
        # (a flying kick) is legitimate and must stay in one piece otherwise.
        wide = poses if expected and len(poses) < expected else []
        if not wide:
            break
        p = max(wide, key=width)
        y0, x0, own = p
        cols = own.sum(0)
        k = max(2, round(width(p) / typical))
        lo, hi = int(width(p) / k * 0.6), int(width(p) - width(p) / k * 0.6)
        cut = lo + int(np.argmin(cols[lo:hi]))
        poses.remove(p)
        for part, dx in ((own[:, :cut], 0), (own[:, cut:], cut)):
            ys, xs = np.nonzero(part)
            if ys.size:
                poses.append([y0 + ys.min(), x0 + dx + xs.min(),
                              part[ys.min():ys.max() + 1, xs.min():xs.max() + 1]])
        print(f"split two touching poses at x={x0 + cut}")

    # Reading order: group poses into rows by vertical overlap (mid-air poses sit
    # at different heights but are still one row), rows top to bottom, then left to right.
    rows = []
    for p in sorted(poses, key=lambda p: p[0]):
        top, bot = p[0], p[0] + p[2].shape[0]
        for row in rows:
            overlap = min(bot, row["bot"]) - max(top, row["top"])
            if overlap > 0.4 * min(bot - top, row["bot"] - row["top"]):
                row["poses"].append(p)
                row["top"], row["bot"] = min(top, row["top"]), max(bot, row["bot"])
                break
        else:
            rows.append({"top": top, "bot": bot, "poses": [p]})
    poses = [p for row in sorted(rows, key=lambda r: r["top"])
             for p in sorted(row["poses"], key=lambda p: p[1] + width(p) / 2)]
    out = []
    for y0, x0, own in poses:
        ys, xs = np.nonzero(own)
        own = own[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        y0, x0 = y0 + ys.min(), x0 + xs.min()
        out.append(([y0, y0 + own.shape[0], x0, x0 + own.shape[1]], own))
    return out


def grid_frames(alpha: np.ndarray, cols: int, rows: int):
    m = alpha > 0.5
    H, W = m.shape
    out = []
    for r in range(rows):
        for c in range(cols):
            t = _tight(m, H * r // rows, H * (r + 1) // rows, W * c // cols, W * (c + 1) // cols)
            if t is not None:
                out.append(t)
    return out


# ----------------------------------------------------------------------------- scaling & placement

DOWNSCALE = Image.BOX  # --filter lanczos switches this to a sharper filter


def resize_rgba(crop: np.ndarray, scale: float) -> np.ndarray:
    h, w = crop.shape[:2]
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    pm = crop.copy()
    pm[..., :3] *= pm[..., 3:4]  # premultiply so background color doesn't bleed into edges
    img = Image.fromarray((pm * 255 + 0.5).astype(np.uint8), "RGBA")
    img = img.resize((nw, nh), DOWNSCALE if scale < 1 else Image.NEAREST)
    out = np.asarray(img).astype(np.float32) / 255
    a = out[..., 3:4]
    rgb = np.where(a > 0, out[..., :3] / np.maximum(a, 1e-6), 0)
    return np.concatenate([np.clip(rgb, 0, 1), a], -1)


def reduce_palette(frames: list[np.ndarray], colors: int) -> list[np.ndarray]:
    widths = [f.shape[1] for f in frames]
    h = max(f.shape[0] for f in frames)
    sheet = np.zeros((h, sum(widths), 4), np.float32)
    x = 0
    for f in frames:
        sheet[:f.shape[0], x:x + f.shape[1]] = f
        x += f.shape[1]
    rgb = Image.fromarray((sheet[..., :3] * 255).astype(np.uint8), "RGB")
    q = rgb.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
    qa = np.asarray(q).astype(np.float32) / 255
    out, x = [], 0
    for f in frames:
        g = f.copy()
        g[..., :3] = qa[:f.shape[0], x:x + f.shape[1]]
        out.append(g)
        x += f.shape[1]
    return out


def head_width(mask: np.ndarray) -> float:
    """Width of the head (hood) in a pose: the widest row near the top, before
    the shoulders start. The head is about as tall as it is wide, so we look at
    the top ~0.55 head-widths and iterate until that's stable."""
    rows = np.nonzero(mask.any(1))[0]
    if rows.size == 0:
        return 0.0
    top = rows[0]
    widths = []
    for r in range(top, min(mask.shape[0], top + mask.shape[0])):
        xs = np.nonzero(mask[r])[0]
        widths.append(xs.max() - xs.min() + 1 if xs.size else 0)
    k = 10
    for _ in range(20):
        w = max(widths[:k])
        nk = max(4, int(0.55 * w))
        if nk == k:
            break
        k = nk
    return float(max(widths[:k]))


def reference_head_width(folder: Path, raw: dict) -> float | None:
    """Head width in the fighter's current idle sprite (game pixels)."""
    idle = raw.get("animations", {}).get("idle")
    if not idle or not (folder / idle["file"]).exists():
        return None
    fw = raw.get("frame_size", [192, 192])[0]
    a = np.asarray(Image.open(folder / idle["file"]).convert("RGBA"))[:, :fw, 3] > 127
    return head_width(a)


def feet_x(f: np.ndarray, align: str) -> tuple[float, int]:
    m = f[..., 3] > 0.5
    ys, xs = np.nonzero(m)
    bottom = int(ys.max())
    if align == "center":
        return (xs.min() + xs.max()) / 2, bottom
    band = ys >= bottom - max(2, int(0.08 * f.shape[0]))
    return (xs[band].min() + xs[band].max()) / 2, bottom


def head_center_x(mask: np.ndarray) -> float:
    rows = np.nonzero(mask.any(1))[0]
    top = rows[0]
    k = max(4, int(0.55 * head_width(mask)))
    xs = np.nonzero(mask[top:top + k].any(0))[0]
    return (xs.min() + xs.max()) / 2


def placements(frames, anchor, align, air_height=None, rear_ref=None):
    """Where each frame goes inside its cell. feet/center: lowest point on the
    anchor. head (for mid-air poses): head centred over the anchor and every
    head at the same height, so the body doesn't jump around between frames."""
    ax, ay = anchor
    out = []
    for f in frames:
        if align == "head":
            fx = head_center_x(f[..., 3] > 0.5)
            out.append((round(ax - fx), ay - (air_height or f.shape[0])))
        elif align == "body":
            # walks and runs: the head stays over the same spot, feet on the ground line,
            # so the legs move under a steady body instead of the body sliding with the feet
            fx = head_center_x(f[..., 3] > 0.5)
            bottom = int(np.nonzero((f[..., 3] > 0.5).any(1))[0].max())
            out.append((round(ax - fx), ay - bottom))
        elif align == "back" and rear_ref is not None:
            # the planted back foot stays exactly where it is in the idle: no sliding
            m = f[..., 3] > 0.5
            bottom = int(np.nonzero(m.any(1))[0].max())
            out.append((round(ax + rear_ref - pixelart.rear_foot_x(m)), ay - bottom))
        else:
            fx, bottom = feet_x(f, align)
            out.append((round(ax - fx), ay - bottom))
    return out


# ----------------------------------------------------------------------------- fighter.json helpers

def repad_fighter(folder: Path, raw: dict, grow_x: int, grow_top: int):
    """Make every frame of this fighter bigger, keeping the feet where they are."""
    fw, fh = raw.get("frame_size", [192, 192])
    nfw, nfh = fw + 2 * grow_x, fh + grow_top
    for anim in raw.get("animations", {}).values():
        p = folder / anim["file"]
        if not p.exists():
            continue
        old = Image.open(p).convert("RGBA")
        n = anim.get("frames", 1)
        new = Image.new("RGBA", (nfw * n, nfh), (0, 0, 0, 0))
        for i in range(n):
            new.paste(old.crop((i * fw, 0, (i + 1) * fw, fh)), (i * nfw + grow_x, grow_top))
        new.save(p)
    ax, ay = raw.get("anchor", [fw // 2, fh - 8])
    raw["frame_size"] = [nfw, nfh]
    raw["anchor"] = [ax + grow_x, ay + grow_top]
    print(f"grew frame_size {fw}x{fh} -> {nfw}x{nfh}, anchor -> {raw['anchor']} (existing strips re-padded)")


def update_json(raw: dict, anim: str, n: int, fps, loop, durations=None):
    anims = raw.setdefault("animations", {})
    entry = anims.get(anim, {})
    entry["file"] = f"{anim}.png"
    entry["frames"] = n
    entry["fps"] = fps if fps is not None else entry.get("fps", DEFAULT_FPS.get(anim, 12))
    if durations:
        if len(durations) != n:
            print(f"!! --durations has {len(durations)} values but there are {n} frames - ignored")
        else:
            entry["durations"] = durations
    elif "durations" in entry and len(entry["durations"]) != n:
        del entry["durations"]  # stale: the frame count changed
    is_loop = loop if loop is not None else entry.get("loop", anim in LOOPING)
    if is_loop:
        entry.pop("loop", None)
    else:
        entry["loop"] = False
    entry["status"] = "draft"  # a fresh import needs a new audit before it's approved
    anims[anim] = entry
    notes = []
    for name, m in raw.get("moves", {}).items():
        if m.get("animation") != anim:
            continue
        a0, a1 = m.get("active", [1, 1])
        na = [min(a0, n - 1), min(a1, n - 1)]
        if na != [a0, a1]:
            m["active"] = na
            notes.append(f"move '{name}': active frames clamped to {na}")
        if m.get("chain_from_frame", 1) > n - 1:
            m["chain_from_frame"] = n - 1
        if is_loop:
            entry["loop"] = False
            notes.append(f"'{anim}' is used by move '{name}', so it plays once (loop=false)")
        notes.append(f"move '{name}' uses this animation: check its hitbox in the viewer")
    return notes


# ----------------------------------------------------------------------------- preview

def write_preview(path: Path, src: np.ndarray, boxes, strip: Image.Image, n, fw, fh, anchor):
    H, W = src.shape[:2]
    k = min(1.0, 900 / W)
    thumb = Image.fromarray((src * 255).astype(np.uint8), "RGBA").resize((max(1, int(W * k)), max(1, int(H * k))))
    checker = Image.new("RGBA", thumb.size, (60, 60, 70, 255))
    checker.alpha_composite(thumb)
    d = ImageDraw.Draw(checker)
    for i, (r0, r1, c0, c1) in enumerate(boxes):
        d.rectangle([c0 * k, r0 * k, c1 * k, r1 * k], outline=(255, 60, 60), width=2)
        d.text((c0 * k + 3, r0 * k + 2), str(i + 1), fill=(255, 255, 0))
    sw = strip.width
    out = Image.new("RGBA", (max(checker.width, sw), checker.height + fh + 24), (34, 30, 44, 255))
    out.paste(checker, (0, 0))
    y = checker.height + 12
    bgc = Image.new("RGBA", (sw, fh), (0, 0, 0, 0))
    dd = ImageDraw.Draw(bgc)
    for yy in range(0, fh, 16):
        for xx in range(0, sw, 16):
            dd.rectangle([xx, yy, xx + 15, yy + 15], fill=(70, 66, 82, 255) if (xx // 16 + yy // 16) % 2 else (54, 50, 64, 255))
    bgc.alpha_composite(strip)
    d2 = ImageDraw.Draw(bgc)
    ax, ay = anchor
    for i in range(n):
        d2.rectangle([i * fw, 0, i * fw + fw - 1, fh - 1], outline=(110, 110, 130))
        d2.line([i * fw, ay, i * fw + fw - 1, ay], fill=(60, 200, 60))
        d2.line([i * fw + ax, ay - 6, i * fw + ax, ay + 6], fill=(255, 220, 0))
    out.paste(bgc, (0, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)


def write_faces(path: Path, before, after, z: int = 8):
    """Head close-ups of every frame: top row as snapped, bottom row as finished
    (palette, outline, cleanup). A face that loses its features shows at a glance."""
    def box(f):
        m = f[..., 3] > 0.5
        ys, xs = np.nonzero(m)
        top, bot = ys.min(), ys.max()
        hh = max(6, int((bot - top) * 0.25))
        cols = np.nonzero(m[top:top + hh].any(0))[0]
        return slice(top, top + hh), slice(cols.min(), cols.max() + 1)
    # the SAME crop for both rows (from the snapped frame), so cleanup that removes
    # an edge pixel can't shift the finished row and make features look moved or lost
    pairs = []
    for b, a in zip(before, after):
        rs, cs = box(b)
        pairs.append((b[rs, cs], a[rs, cs]))
    W = sum(max(b.shape[1], a.shape[1]) * z + 12 for b, a in pairs)
    H = max(max(b.shape[0], a.shape[0]) for b, a in pairs) * z
    img = Image.new("RGBA", (max(1, W), 2 * H + 30), (104, 104, 120, 255))
    d = ImageDraw.Draw(img)
    d.text((4, 2), "snapped", fill=(255, 255, 0))
    d.text((4, H + 16), "finished", fill=(255, 255, 0))
    x = 0
    for b, a in pairs:
        for row, f in ((0, b), (1, a)):
            im = Image.fromarray((np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
            img.alpha_composite(im.resize((im.width * z, im.height * z), Image.NEAREST), (x, 14 + row * (H + 14)))
        x += max(b.shape[1], a.shape[1]) * z + 12
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="raw sheet (png/jpg/webp)")
    ap.add_argument("--add", action="append", metavar="IMAGE",
                    help="also take poses from another sheet (numbered after the first sheet's; use with --order)")
    ap.add_argument("fighter", help="fighter id, e.g. hero")
    ap.add_argument("animation", help="animation name, e.g. walk")
    ap.add_argument("--frames", type=int, help="number of poses you expect")
    ap.add_argument("--grid", help="cut into equal cells instead of detecting, e.g. 6x1")
    ap.add_argument("--order", help="reorder detected poses, e.g. 1,2,3,2 (1-based; repeats allowed)")
    ap.add_argument("--height", type=int, help="height in game pixels of the tallest pose in this sheet")
    ap.add_argument("--scale", type=float, help="exact scale factor instead of --height")
    ap.add_argument("--native", action="store_true",
                    help="keep every pose at its own true pixel size (no resizing at all). Best for faces: "
                         "any resize smears 1-pixel features")
    ap.add_argument("--ref-pose", type=int, metavar="N",
                    help="mixing sheets: scale EACH sheet so its N-th pose (a standard upright guard) is --height tall")
    ap.add_argument("--ref-by", choices=["height", "head"], default="height",
                    help="with --ref-pose: match each sheet's reference pose by height (default) or by head "
                         "size (more reliable when the guard is drawn more or less crouched)")
    ap.add_argument("--match-head", type=int, metavar="POSE",
                    help="scale so pose POSE's head is the same size as in the idle (best for crouches, "
                         "jumps, raised arms - anything that isn't standing upright)")
    ap.add_argument("--normalize", dest="normalize", action="store_true", default=None,
                    help="scale each pose to the same height (default on for idle/walk/run)")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false")
    ap.add_argument("--smooth", action="store_true",
                    help="old smooth mode: no pixel snapping, palette lock or outline")
    ap.add_argument("--snap-colors", type=int, default=64, help="colours the snapper may use per pose")
    ap.add_argument("--pixel-size", type=float,
                    help="source pixel size if known (10 for art made from a pose board); default: detect")
    ap.add_argument("--palette-colors", type=int, default=48,
                    help="size of the fighter's locked palette when it's first created")
    ap.add_argument("--extend-palette", type=int, default=0, metavar="N",
                    help="add up to N colours this sheet needs to the locked palette (new materials)")
    ap.add_argument("--no-outline", action="store_true", help="don't enforce the dark outline")
    ap.add_argument("--no-despeckle", action="store_true")
    ap.add_argument("--durations", help="milliseconds per frame, e.g. 60,120,120,80 (overrides --fps)")
    ap.add_argument("--align", choices=["feet", "center", "head", "back", "body"], default="feet",
                    help="feet (default) for ground poses, back = keep the back foot where it is in the idle "
                         "(attacks, no sliding), head for mid-air poses (jump, flying kick)")
    ap.add_argument("--bg", help="background color like '#00ff00' (default: auto-detect)")
    ap.add_argument("--tolerance", type=float, default=0.25, help="background color tolerance 0..1 (default 0.25)")
    ap.add_argument("--colors", type=int, default=0, help="reduce to N colors (0 = off; try 32-64)")
    ap.add_argument("--soft", action="store_true", help="keep soft (semi-transparent) edges")
    ap.add_argument("--filter", choices=["box", "lanczos"], default="box",
                    help="downscaling: box (default, smooth) or lanczos (sharper small details like eyes)")
    ap.add_argument("--detail", type=int, default=1, choices=[1, 2],
                    help="with --native: 2 = sample a half-size grid (keeps Nano's fine face lines; "
                         "sprites come out twice as big, for a 2x game resolution)")
    ap.add_argument("--size", type=float, default=1.0,
                    help="with --native: draw the sprite this much bigger/smaller (e.g. 0.9) by sampling "
                         "the ORIGINAL art with bigger/smaller cells - never by resizing finished pixels")
    ap.add_argument("--erase", action="append", metavar="X0,Y0,X1,Y1",
                    help="paint this rectangle of the MAIN sheet (source pixels) with the background "
                         "colour before anything else: removes label text touching a pose. Repeatable")
    ap.add_argument("--stabilize", nargs="?", const="chain", choices=["chain", "loop", "first"],
                    help="frames that are mostly the same drawing (idle, rocking): pixels whose colour "
                         "only flips between near-equal shades from frame to frame keep the previous "
                         "frame's colour, so still parts don't shimmer. '--stabilize loop' also calms the "
                         "seam from the last frame back to the first (idles, walks)")
    ap.add_argument("--match-colors", action="store_true",
                    help="with --add: shift each extra sheet's colours to match the main sheet "
                         "(a frame generated later often has redder hair, lighter skin...)")
    ap.add_argument("--no-shadow", dest="shadow", action="store_false", default=True,
                    help="keep grey ground shadows under the feet (removed by default)")
    ap.add_argument("--shrink", type=int, default=0, metavar="PX",
                    help="trim N source pixels off the outline (removes a white or colored halo)")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--loop", dest="loop", action="store_true", default=None)
    ap.add_argument("--once", dest="loop", action="store_false")
    ap.add_argument("--grow", action="store_true", help="enlarge frame_size if poses don't fit")
    ap.add_argument("--dry-run", action="store_true", help="only write the preview image")
    args = ap.parse_args()
    global DOWNSCALE
    if args.native:
        args.scale, args.normalize = 1.0, False
    DOWNSCALE = Image.LANCZOS if args.filter == "lanczos" else Image.BOX
    pixel = not args.smooth
    if pixel:
        DOWNSCALE = Image.NEAREST  # never blend pixels

    folder = find_fighter(args.fighter)
    jpath = folder / "fighter.json"
    raw = json.loads(jpath.read_text(encoding="utf-8"))
    settings = raw.setdefault("sprite_import", {})

    src_img = Image.open(args.image).convert("RGBA")
    src = np.asarray(src_img).astype(np.float32) / 255
    if args.erase:
        src = src.copy()
        b = 4
        border = np.concatenate([src[:b, :, :3].reshape(-1, 3), src[-b:, :, :3].reshape(-1, 3)])
        fill = parse_color(args.bg) if args.bg else np.median(border, axis=0)
        for r in args.erase:
            x0, y0, x1, y1 = (int(v) for v in r.split(","))
            src[y0:y1, x0:x1, :3] = fill
        print(f"erase: painted {len(args.erase)} area(s) with the background colour")
    keyed, bg = remove_background(src, parse_color(args.bg) if args.bg else None, args.tolerance, despill=False)
    if bg is not None:
        print("background color:", "#" + "".join(f"{int(c * 255):02x}" for c in bg))
    else:
        print("image already has transparency - not keying")

    keyed[..., 3] = clean_specks(keyed[..., 3])
    if args.shrink:
        # trim a light/dark halo the art was drawn with: erode the outline by N source px
        from scipy import ndimage
        solid = ndimage.binary_erosion(keyed[..., 3] > 0.5, iterations=args.shrink)
        keyed[..., 3] *= solid
    if args.grid:
        c, r = (int(v) for v in args.grid.lower().split("x"))
        found = [(b, None) for b in grid_frames(keyed[..., 3], c, r)]
    else:
        found = detect_frames(keyed[..., 3], args.frames)
    boxes = [b for b, _ in found]
    if not boxes:
        sys.exit("No poses found. Is the background a flat color? Try --bg '#rrggbb' or a higher --tolerance.")
    if args.frames and len(boxes) != args.frames:
        print(f"!! found {len(boxes)} poses but --frames is {args.frames}. Poses may touch each other: "
              f"try --grid {args.frames}x1, or check the preview.")
    crops = []
    sheet_poses = [[]]  # crop indices per sheet (main sheet first, then each --add)
    for (r0, r1, c0, c1), own in found:
        crop = keyed[r0:r1, c0:c1].copy()
        if own is not None:
            crop[..., 3] *= own  # only this pose's pixels, not an overlapping neighbour's
        sheet_poses[0].append(len(crops))
        crops.append(crop)
    for extra in args.add or []:
        # poses from another sheet, numbered after the ones above (for --order)
        e = np.asarray(Image.open(extra).convert("RGBA")).astype(np.float32) / 255
        ek, _ = remove_background(e, parse_color(args.bg) if args.bg else None, args.tolerance, despill=False)
        ek[..., 3] = clean_specks(ek[..., 3])
        efound = detect_frames(ek[..., 3], None)
        print(f"--add {Path(extra).name}: poses {len(crops) + 1}-{len(crops) + len(efound)}")
        sheet_poses.append([])
        for (r0, r1, c0, c1), own in efound:
            crop = ek[r0:r1, c0:c1].copy()
            if own is not None:
                crop[..., 3] *= own
            sheet_poses[-1].append(len(crops))
            crops.append(crop)
    if pixel and bg is not None:
        peeled = sum(pixelart.defringe(c, bg) for c in crops)
        if peeled:
            print(f"defringe: peeled {peeled} background-blend px off the outlines")
    if args.shadow and bg is not None:   # a sheet that already has transparency has no ground to clean up
        gone = sum(remove_shadow(c, bg=bg) for c in crops)
        if gone:
            print(f"shadow: removed {gone} ground-shadow px under the feet (keep with --no-shadow)")
    if bg is not None:
        # only now take the key colour's tint off the edges (the shadow search needed it)
        crops = [despill_edges(c, bg) for c in crops]
    if pixel and args.native:
        # One exact pixel size per sheet (the median the snapper measures over its
        # poses), so a pose the snapper misjudges can't come out bigger or smaller.
        # --detail 2 samples a half-size grid: Nano draws faces finer than the body.
        sizes = []
        ref_head = None
        originals = list(crops)
        for k, idxs in enumerate(sheet_poses):
            g = args.pixel_size or float(np.median([pixelart.detect_pixel_size(originals[i]) for i in idxs]))
            for i in idxs:
                crops[i] = pixelart.snap_grid(originals[i], g / args.detail / args.size)
            hw = float(np.median([head_width(crops[i][..., 3] > 0.5) for i in idxs]))
            if k == 0:
                ref_head = hw
            elif ref_head and abs(hw / ref_head - 1) > 0.02:
                # an --add sheet drawn at another scale (e.g. a single frame made later):
                # sample it so its head comes out as wide as the main sheet's
                g *= hw / ref_head
                for i in idxs:
                    crops[i] = pixelart.snap_grid(originals[i], g / args.detail / args.size)
                print(f"--add sheet {k}: drawn at another scale, head matched to the main sheet")
            sizes.append(f"{g:.2f}")
        if args.match_colors and len(sheet_poses) > 1:
            # sheets generated separately drift in colour (redder hair, lighter skin...):
            # shift each --add sheet's colours so their spread matches the main sheet
            def stats(idxs):
                px = np.concatenate([crops[i][crops[i][..., 3] > 0.5][:, :3] for i in idxs])
                return px.mean(0), px.std(0) + 1e-4
            m0, s0 = stats(sheet_poses[0])
            for k, idxs in enumerate(sheet_poses[1:], 1):
                mk, sk = stats(idxs)
                for i in idxs:
                    c = crops[i]
                    c[..., :3] = np.clip((c[..., :3] - mk) * (s0 / sk) + m0, 0, 1)
                print(f"--add sheet {k}: colours matched to the main sheet")
        print(f"pixel size per sheet: {', '.join(sizes)} source px" +
              (f", sampled at 1/{args.detail} for detail" if args.detail > 1 else "") +
              (f", size {args.size:g}" if args.size != 1 else ""))
        print("snapped to true pixels:", " ".join(f"{c.shape[1]}x{c.shape[0]}" for c in crops))
    elif pixel:
        # Snap every pose to its hidden pixel grid -> real pixels, at Flow's own pixel size.
        # All the sizing below (height, ref-pose, match-head) then works in true pixels.
        native = []
        for i, c in enumerate(crops):
            crops[i] = pixelart.snap(c, args.snap_colors, args.pixel_size)
            native.append(f"{crops[i].shape[1]}x{crops[i].shape[0]}")
        print("snapped to true pixels:", " ".join(native))
    # --ref-pose: every sheet is scaled on its own, so its standard pose is --height tall.
    # Different Flow renders draw the character at different sizes; this keeps mixed poses consistent.
    crop_scale = None
    if args.ref_pose:
        target = args.height or settings.get("height", 150)
        crop_scale = {}
        for k, idxs in enumerate(sheet_poses):
            if args.ref_pose > len(idxs):
                sys.exit(f"--ref-pose {args.ref_pose}: sheet {k + 1} only has {len(idxs)} poses")
            ref_crop = crops[idxs[args.ref_pose - 1]]
            if args.ref_by == "head":
                ref_w = reference_head_width(folder, raw)
                if ref_w is None:
                    sys.exit("--ref-by head needs an imported idle animation to compare against")
                s = ref_w / head_width(ref_crop[..., 3] > 0.5)
                how = f"head -> {ref_w:.0f}px wide like the idle"
            else:
                s = target / ref_crop.shape[0]
                how = f"-> {target}px tall"
            for i in idxs:
                crop_scale[i] = s
            print(f"ref-pose: sheet {k + 1} scaled {s:.3f} (its pose {args.ref_pose} {how})")
    if args.match_head:
        ref = reference_head_width(folder, raw)
        if ref is None:
            sys.exit("--match-head needs an imported idle animation to compare against")
        src_w = head_width(crops[args.match_head - 1][..., 3] > 0.5)
        args.scale = ref / src_w
        print(f"match-head: idle head is {ref:.0f}px wide, pose {args.match_head}'s head is {src_w:.0f}px "
              f"-> scale {args.scale:.3f}")
    all_crops = list(crops)
    idx = [int(v) - 1 for v in args.order.split(",")] if args.order else list(range(len(crops)))
    crops = [all_crops[i] for i in idx]

    target_h = args.height or settings.get("height", 150)
    tallest = max(c.shape[0] for c in crops)
    scale = args.scale or target_h / tallest
    normalize = args.normalize if args.normalize is not None else args.animation in LOOPING
    if crop_scale:
        frames = [resize_rgba(all_crops[i], crop_scale[i]) for i in idx]
        scale = crop_scale[idx[0]]
    elif normalize and not args.scale:
        # AI sheets often draw each pose at a slightly different size: make every pose the same height
        frames = [resize_rgba(c, target_h / c.shape[0]) for c in crops]
        print("normalize: every pose scaled to the same height (turn off with --no-normalize)")
    else:
        frames = [resize_rgba(c, scale) for c in crops]
    if not args.soft:
        for f in frames:
            f[..., 3] = (f[..., 3] >= 0.5).astype(np.float32)
    if args.colors and not pixel:
        frames = reduce_palette(frames, args.colors)
    if pixel:
        pal = pixelart.load_palette(folder)
        if pal is None:
            pal = pixelart.build_palette(frames, args.palette_colors)
            if not args.dry_run:
                pixelart.save_palette(folder, pal, f"Created from '{args.animation}'.")
            print(f"palette: locked {len(pal)} colours from this import (palette.json)")
        elif args.extend_palette:
            pal, added = pixelart.extend_palette(pal, frames, args.extend_palette)
            if added and not args.dry_run:
                pixelart.save_palette(folder, pal, "Extended by later imports.")
            print(f"palette: added {added} colour(s)")
        snapped_frames = [f.copy() for f in frames]   # for the before/after face check
        err = pixelart.map_to_palette(frames, pal)
        print(f"palette: {len(pal)} colours, mean mapping error {err:.3f}"
              + ("  (high: this sheet has colours the palette lacks - try --extend-palette 4)" if err > 0.06 else ""))
        from clean_sprite import clean_frame
        fixed_o = fixed_d = removed = 0
        for f in frames:
            removed += clean_frame(f, 6)
            if not args.no_outline:
                fixed_o += pixelart.enforce_outline(f, pixelart.outline_color(pal))
            if not args.no_despeckle:
                fixed_d += pixelart.despeckle(f, pal)
        print(f"cleanup: {fixed_o} outline px, {fixed_d} lone px fixed, {removed} stray px removed")
    fw, fh = raw.get("frame_size", [192, 192])
    anchor = raw.get("anchor", [fw // 2, fh - 8])
    # head alignment: every head at the height of the sheet's tallest pose, so
    # two animations imported from the same sheet (jump, jump kick) line up
    air_h = round(max(c.shape[0] for c in all_crops) * scale) if args.align == "head" else None
    rear_ref = None
    if args.align == "back":
        idle = raw.get("animations", {}).get("idle")
        if idle and (folder / idle["file"]).exists() and args.animation != "idle":
            m = np.asarray(Image.open(folder / idle["file"]).convert("RGBA"))[:, :fw, 3] > 127
            rear_ref = pixelart.rear_foot_x(m) - anchor[0]
        else:
            print("!! --align back needs an imported idle to compare with - using feet alignment")
    pos = placements(frames, anchor, args.align, air_h, rear_ref)
    over_l = max(0, max(-ox for ox, oy in pos))
    over_r = max(0, max(ox + f.shape[1] - fw for (ox, oy), f in zip(pos, frames)))
    over_t = max(0, max(-oy for ox, oy in pos))
    if over_l or over_r or over_t:
        if args.grow and not args.dry_run:
            gx = -(-max(over_l, over_r) // 8) * 8
            gt = -(-over_t // 8) * 8
            repad_fighter(folder, raw, gx, gt)
            fw, fh = raw["frame_size"]
            anchor = raw["anchor"]
            pos = placements(frames, anchor, args.align, air_h, rear_ref)
        else:
            print(f"!! poses stick out of the {fw}x{fh} frame (left {over_l}px, right {over_r}px, top {over_t}px) "
                  f"and will be cut off. Use --grow to enlarge the frames, or a smaller --height.")

    n = len(frames)
    placed = []
    for i, (f, (ox, oy)) in enumerate(zip(frames, pos)):
        cell = np.zeros((fh, fw, 4), np.float32)
        h, w = f.shape[:2]
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(fw, ox + w), min(fh, oy + h)
        if x1 > x0 and y1 > y0:
            cell[y0:y1, x0:x1] = f[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        placed.append(cell)
    if args.stabilize and n > 1:
        print(f"stabilize: {pixelart.stabilize(placed, ref=args.stabilize)} px kept from the "
              f"{'first' if args.stabilize == 'first' else 'previous'} frame (near-equal shades)")
        if pixel and not args.no_despeckle:
            for cell in placed:   # copying can leave a lone pixel next to a redrawn one
                pixelart.despeckle(cell, pal)
    strip = np.concatenate(placed, 1) if placed else np.zeros((fh, 0, 4), np.float32)
    strip_img = Image.fromarray((strip * 255 + 0.5).astype(np.uint8), "RGBA")

    print(f"{n} frame(s), scale {scale:.3f} (tallest source pose {tallest}px -> {round(tallest * scale)}px)")
    for i, (c, f) in enumerate(zip(crops, frames)):
        print(f"  frame {i + 1}: source {c.shape[1]}x{c.shape[0]} -> {f.shape[1]}x{f.shape[0]}")

    preview = GUIDES / args.fighter / f"{args.animation}_import.png"
    write_preview(preview, keyed, boxes, strip_img, n, fw, fh, anchor)
    print("preview:", preview)
    if pixel:
        faces = GUIDES / args.fighter / f"{args.animation}_faces.png"
        write_faces(faces, snapped_frames, frames)
        print("faces before/after:", faces, " <- check that the faces survived")
    if args.dry_run:
        print("(dry run - nothing in the game was changed)")
        return

    out = folder / f"{args.animation}.png"
    # hand edits (viewer, nudges, other art programs) = old PNG vs its import copy
    edits = editlayer.capture(folder, out.name)
    if out.exists():
        bdir = folder / "_backup"
        bdir.mkdir(exist_ok=True)
        out.replace(bdir / f"{args.animation}_{time.strftime('%Y%m%d_%H%M%S')}.png")
    final, edit_note = editlayer.after_import(folder, out.name, np.asarray(strip_img).copy(), edits)
    Image.fromarray(final, "RGBA").save(out)
    if edit_note:
        print(edit_note)
    if args.animation in ("idle", "walk") and not args.scale:
        settings["height"] = target_h
    durations = [int(v) for v in args.durations.split(",")] if args.durations else None
    notes = update_json(raw, args.animation, n, args.fps, args.loop, durations)
    jsonfmt.save(jpath, raw)
    recipes.record(folder, "import_sprites", args.animation, sys.argv[1:])
    print(f"wrote {out.relative_to(CONTENT.parent)} and updated fighter.json (recipe recorded)")
    for note in notes:
        print("  -", note)
    print(f"\nCheck it:  python tools/viewer.py {args.fighter}")


if __name__ == "__main__":
    main()
