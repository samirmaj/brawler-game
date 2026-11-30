"""Pixel-art processing for the import pipeline.

AI "pixel art" is drawn with fake pixels: blurry blocks of uneven size, extra
in-between colours and soft halos. These steps turn it into real pixel art:

  snap()            find the image's hidden pixel grid and sample one colour per
                    cell (Sprite Fusion Pixel Snapper) -> true 1:1 pixels
  palette           every character has a locked palette (palette.json in its
                    folder); all frames are mapped onto it, so colours can't drift
  enforce_outline() silhouette-edge pixels that aren't dark become the outline
                    colour: kills halos, gives every sprite the same outline
  despeckle()       a lone pixel unlike all 8 neighbours takes the majority colour
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

PALETTE_FILE = "palette.json"


# ----------------------------------------------------------------------------- grid snapping

def snap(crop: np.ndarray, colors: int = 64, pixel_size: float | None = None) -> np.ndarray:
    """RGBA float crop at source resolution -> RGBA float at true pixel resolution.
    pixel_size: the source's pixel size if known (e.g. 10 for art drawn from a pose board);
    otherwise it's detected, which is usually right but not always."""
    try:
        import pixel_snapper as ps
    except ImportError:
        raise SystemExit("Pixel snapping needs the pixel-snapper package:  python -m pip install pixel-snapper")
    img = Image.fromarray((np.clip(crop, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    out = ps.process_image(buf.getvalue(), ps.PixelSnapperConfig(k_colors=colors, pixel_size_override=pixel_size))
    a = np.asarray(Image.open(io.BytesIO(bytes(out))).convert("RGBA")).astype(np.float32) / 255
    a[..., 3] = (a[..., 3] >= 0.5).astype(np.float32)
    ys, xs = np.nonzero(a[..., 3])
    if ys.size == 0:
        return a
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()



def detect_pixel_size(crop: np.ndarray) -> float:
    """The art's pixel size in source pixels, measured by the snapper."""
    out = snap(crop, 64, None)
    a = crop[..., 3] > 0.5
    ys, xs = np.nonzero(a)
    return float(((ys.max() - ys.min() + 1) / out.shape[0] + (xs.max() - xs.min() + 1) / out.shape[1]) / 2)


def _phase(profile: np.ndarray, g: float) -> float:
    """Grid offset in [0, g) whose lines sit on the strongest colour edges."""
    best, best_p = -1.0, 0.0
    n = len(profile)
    for p in np.arange(0, g, 0.25):
        pos = np.arange(p, n - 1, g)
        i = np.floor(pos).astype(int)
        f = pos - i
        v = (profile[i] * (1 - f) + profile[np.minimum(i + 1, n - 1)] * f).sum() / max(1, len(pos))
        if v > best:
            best, best_p = v, p
    return best_p


def snap_grid(crop: np.ndarray, g: float) -> np.ndarray:
    """Resample an RGBA float crop onto an exact grid of g source pixels per art
    pixel (g may be fractional, e.g. 4.42 or a half grid of 2.21). Each art pixel
    takes the median colour of its cell's centre, so lines thinner than a cell
    but centred in it survive and JPEG noise doesn't."""
    rgb, a = crop[..., :3], crop[..., 3]
    lum = rgb @ np.array([0.299, 0.587, 0.114]) * (a > 0.5) + (a <= 0.5) * -1
    gx = np.abs(np.diff(lum, axis=1)).sum(0)
    gy = np.abs(np.diff(lum, axis=0)).sum(1)
    px, py = _phase(np.append(gx, 0), g), _phase(np.append(gy, 0), g)
    H, W = a.shape
    xs = np.arange(px - g, W, g)
    ys = np.arange(py - g, H, g)
    out = np.zeros((len(ys), len(xs), 4), np.float32)
    m = 0.25 * g  # sample the inner half of each cell
    for j, y0 in enumerate(ys):
        r0, r1 = int(np.floor(max(0, y0 + m))), int(np.ceil(min(H, y0 + g - m)))
        if r1 <= r0:
            continue
        for i, x0 in enumerate(xs):
            c0, c1 = int(np.floor(max(0, x0 + m))), int(np.ceil(min(W, x0 + g - m)))
            if c1 <= c0:
                continue
            cell_a = a[r0:r1, c0:c1] > 0.5
            if cell_a.mean() < 0.5:
                continue
            out[j, i, :3] = np.median(rgb[r0:r1, c0:c1][cell_a], axis=0)
            out[j, i, 3] = 1
    yy, xx = np.nonzero(out[..., 3])
    if yy.size == 0:
        return out
    return out[yy.min():yy.max() + 1, xx.min():xx.max() + 1].copy()


# ----------------------------------------------------------------------------- palette

def _weighted_dist2(px: np.ndarray, pal: np.ndarray) -> np.ndarray:
    """(N,3) x (K,3) -> (N,K) squared distances, weighted roughly like the eye."""
    d = px[:, None, :] - pal[None, :, :]
    return (d ** 2 * np.array([2.0, 4.0, 3.0])).sum(-1)


def load_palette(folder: Path) -> np.ndarray | None:
    p = folder / PALETTE_FILE
    if not p.exists():
        return None
    return np.array(json.loads(p.read_text(encoding="utf-8"))["colors"], np.float32) / 255


def save_palette(folder: Path, pal: np.ndarray, note: str):
    cols = [[int(round(v * 255)) for v in c] for c in pal]
    cols.sort(key=lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])  # dark -> light
    data = {"_comment": "Locked palette: every sprite of this fighter is mapped onto these colours. "
                        "The darkest one is the outline colour. " + note,
            "colors": cols}
    from engine import jsonfmt
    jsonfmt.save(folder / PALETTE_FILE, data)


def _opaque_pixels(frames) -> np.ndarray:
    return np.concatenate([f[f[..., 3] > 0.5][:, :3] for f in frames if (f[..., 3] > 0.5).any()])


def build_palette(frames, n: int) -> np.ndarray:
    """Pick n colours that cover every material, not just the biggest areas.
    Counting pixels would give the black jacket ten shades and the small face
    one (a grey face, lost eyes). So each distinct colour counts almost equally:
    its pixel count is flattened to count**0.25 before choosing."""
    px = np.round(_opaque_pixels(frames) * 255).astype(np.int32)
    uniq, counts = np.unique(px, axis=0, return_counts=True)
    reps = np.maximum(1, np.round(counts ** 0.25)).astype(int)
    px = np.repeat(uniq, reps, axis=0).astype(np.float32) / 255
    img = Image.fromarray((px[None] * 255 + 0.5).astype(np.uint8), "RGB")
    q = img.quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = np.array(q.getpalette()[:3 * n], np.float32).reshape(-1, 3) / 255
    used = np.unique(np.asarray(q))
    return pal[used]


def extend_palette(pal: np.ndarray, frames, n_new: int, min_dist: float = 0.08) -> tuple[np.ndarray, int]:
    """Add up to n_new colours that this import needs and the palette doesn't have."""
    cand = build_palette(frames, max(n_new * 2, 8))
    d = np.sqrt(_weighted_dist2(cand, pal).min(1) / 9)
    order = np.argsort(-d)
    add = [cand[i] for i in order[:n_new] if d[i] > min_dist]
    return (np.concatenate([pal, np.array(add)]) if add else pal), len(add)


def color_family(rgb: np.ndarray, sat: float = 0.15) -> np.ndarray:
    """0 neutral (greys, white), 1 blue (jeans), 2 warm (skin, hair, red shoes), 3 dark (outline, jacket).
    rgb in 0..1, any shape (..., 3)."""
    mx, mn = rgb.max(-1), rgb.min(-1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    dd = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) * 60
    f = np.zeros(h.shape, np.int8)
    f[(s > sat) & (h > 180) & (h < 260)] = 1
    f[(s > sat) & ((h < 50) | (h > 330))] = 2
    f[mx < 0.22] = 3
    return f


def map_to_palette(frames, pal: np.ndarray) -> float:
    """Recolour every opaque pixel to its nearest palette colour (in place). Returns mean error.
    Family-locked: a pixel only takes a colour of its own family (grey stays grey, blue stays
    blue, warm stays warm). Plain nearest-colour let a cool hood shadow become a jeans blue-grey
    and a warm grey become hair brown - the stray colours inside materials. A pixel crosses
    families only if the palette has nothing of its own family."""
    errs = []
    fq = color_family(pal)
    for f in frames:
        m = f[..., 3] > 0.5
        if not m.any():
            continue
        px = f[m][:, :3]
        d = _weighted_dist2(px, pal)
        d_plain = d
        # borderline pixels (cream soles, warm greys) may take either family
        f_lo, f_hi = color_family(px, 0.08), color_family(px, 0.24)
        d = d + ((f_lo[:, None] != fq[None, :]) & (f_hi[:, None] != fq[None, :])) * 10.0
        i = d.argmin(1)
        errs.append(np.sqrt(d_plain[np.arange(len(i)), i] / 9).mean())
        rgb = f[..., :3]
        rgb[m] = pal[i]
    return float(np.mean(errs)) if errs else 0.0


def outline_color(pal: np.ndarray) -> np.ndarray:
    lum = pal @ np.array([0.299, 0.587, 0.114])
    return pal[int(lum.argmin())]


# ----------------------------------------------------------------------------- cleanup

def touches_all8(a: np.ndarray, straight_only: bool = False) -> np.ndarray:
    """True where every neighbour (4 straight, plus 4 diagonal unless straight_only) is solid."""
    p = np.pad(a, 1)
    m = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    if not straight_only:
        m &= p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:]
    return m


def defringe(crop: np.ndarray, bg: np.ndarray, depth: int = 3) -> int:
    """Peel the background's anti-aliasing fringe off a keyed source crop (in
    place): pixels on the silhouette edge that are a blend of the background and
    the dark outline. Peels up to `depth` source pixels and stops at the outline."""
    rgb, a = crop[..., :3], crop[..., 3] > 0.5
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    sat = rgb.max(-1) - rgb.min(-1)
    bg_lum = float(bg @ np.array([0.299, 0.587, 0.114]))
    dist = np.sqrt(((rgb - bg) ** 2).sum(-1))
    if bg_lum > 0.7:      # white / light grey background: the fringe is light and grey
        fringe = (lum > 0.45) & (sat < 0.12) & (lum > bg_lum - 0.45)
    else:                 # coloured key (green, magenta): the fringe is tinted towards it
        fringe = dist < 0.45
    removed = 0
    for _ in range(depth):
        edge = a & ~touches_all8(a)
        kill = edge & fringe
        if not kill.any():
            break
        a &= ~kill
        removed += int(kill.sum())
    crop[..., 3] = np.where(a, crop[..., 3], 0)
    return removed


def enforce_outline(f: np.ndarray, color: np.ndarray, max_lum: float = 0.3) -> int:
    """Silhouette-edge pixels lighter than max_lum become the outline colour."""
    a = f[..., 3] > 0.5
    edge = a & ~touches_all8(a, straight_only=True)
    corner = a & ~touches_all8(a)   # also pixels that touch the outside only diagonally
    lum = f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114
    # straight edges: anything lighter than the outline; diagonal corners: clearly
    # light pixels (the stair-steps of a sloped outline, where halos hide)
    bad = (edge & (lum > max_lum)) | (corner & (lum > 0.45))
    f[bad, :3] = color
    return int(bad.sum())


def despeckle(f: np.ndarray, pal: np.ndarray, passes: int = 4) -> int:
    """A pixel whose colour matches none of its 8 neighbours, while at least 5 of
    them agree on one colour, takes that colour. Needs palette-mapped input.
    Repeats until nothing changes (fixing one lone pixel can expose the next)."""
    total = 0
    for _ in range(passes):
        n = _despeckle_once(f, pal)
        total += n
        if not n:
            break
    return total


def _despeckle_once(f: np.ndarray, pal: np.ndarray) -> int:
    a = f[..., 3] > 0.5
    H, W = a.shape
    keys = (np.round(f[..., :3] * 255).astype(np.int64) * [65536, 256, 1]).sum(-1)
    pkeys = (np.round(pal * 255).astype(np.int64) * [65536, 256, 1]).sum(-1)
    lookup = {int(k): i for i, k in enumerate(pkeys)}
    idx = np.full((H, W), -1, np.int64)
    idx[a] = [lookup.get(int(k), -1) for k in keys[a]]
    pad = np.pad(idx, 1, constant_values=-1)
    nb = np.stack([pad[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx]
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)])
    same = (nb == idx[None]).sum(0)
    all_opaque = (nb >= 0).all(0)
    counts = np.stack([(nb == k).sum(0) for k in range(len(pal))])
    maj, majc = counts.argmax(0), counts.max(0)
    fix = a & (idx >= 0) & all_opaque & (same == 0) & (majc >= 5)
    # keep deliberate details: a single pixel that contrasts strongly with its
    # surroundings (a pupil, an eye glint, a tooth) is art, not noise
    lum = pal @ np.array([0.299, 0.587, 0.114])
    contrast = np.abs(lum[np.maximum(idx, 0)] - lum[maj])
    fix &= contrast < 0.12
    f[fix, :3] = pal[maj[fix]]
    return int(fix.sum())


# ----------------------------------------------------------------------------- alignment

def rear_foot_x(mask: np.ndarray) -> float:
    """x of the back foot (facing right = the leftmost foot touching the ground)."""
    ys, xs = np.nonzero(mask)
    bottom = ys.max()
    band = ys >= bottom - max(2, int(0.06 * (bottom - ys.min() + 1)))
    cols = np.unique(xs[band])
    split = np.nonzero(np.diff(cols) > 1)[0]
    first = cols[: split[0] + 1] if split.size else cols
    return float(first.min() + first.max()) / 2


# ----------------------------------------------------------------------------- frame-to-frame changes

def frame_changes(prev: np.ndarray, cur: np.ndarray, block: int = 8, search: int = 5,
                  rigid: float = 0.2, return_rigid: bool = False):
    """Find pixels that changed between two frames although their part of the
    body didn't really change: a hair strand that flips, a fold that appears.

    Each block x block tile of `cur` is matched against `prev` shifted by up to
    `search` px (the body part may have moved). If the best match leaves only a
    few pixels different (under `rigid` of the tile), the part moved as a whole
    and those few pixels are flicker. Tiles that changed a lot (a leg bending)
    are real motion and aren't marked.

    prev, cur: RGBA uint8 frames of the same size.
    Returns (mask of flicker pixels, (dy, dx) offset per pixel into prev)."""
    H, W = cur.shape[:2]
    ca = cur[..., 3] > 0
    cc = cur[..., :3].astype(np.int16)
    best_err = None
    S = search
    pp = np.zeros((H + 2 * S, W + 2 * S, 4), np.uint8)
    pp[S:S + H, S:S + W] = prev
    bh, bw = -(-H // block), -(-W // block)

    def tiles(m):
        pad = np.zeros((bh * block, bw * block), np.float32)
        pad[:H, :W] = m
        return pad.reshape(bh, block, bw, block).sum((1, 3))

    solid_t = tiles(ca | (prev[..., 3] > 0))
    for dy in range(-S, S + 1):
        for dx in range(-S, S + 1):
            sh = pp[S + dy:S + dy + H, S + dx:S + dx + W]
            sa = sh[..., 3] > 0
            diff = (ca != sa) | (ca & (np.abs(cc - sh[..., :3]).sum(-1) > 40))
            err = tiles(diff)
            cost = err + 0.01 * (abs(dy) + abs(dx))   # prefer no movement on ties
            if best_err is None:
                best_err, best_cost = err.copy(), cost
                best_d = np.zeros((bh, bw, 2), np.int8)
                best_diff = {(0, 0): None}
            better = cost < best_cost
            best_cost = np.where(better, cost, best_cost)
            best_err = np.where(better, err, best_err)
            best_d[better] = (dy, dx)
    # per-pixel: compare with the tile's best offset
    mask = np.zeros((H, W), bool)
    rigid_px = np.zeros((H, W), bool)     # pixels in tiles that moved as one piece
    offs = np.zeros((H, W, 2), np.int8)
    for ty in range(bh):
        for tx in range(bw):
            y0, x0 = ty * block, tx * block
            y1, x1 = min(H, y0 + block), min(W, x0 + block)
            dy, dx = best_d[ty, tx]
            offs[y0:y1, x0:x1] = (dy, dx)
            n = solid_t[ty, tx]
            e = best_err[ty, tx]
            if n >= 0.25 * block * block and e <= rigid * n:
                rigid_px[y0:y1, x0:x1] = True
            if n < 0.25 * block * block or e == 0 or e > rigid * n:
                continue
            sh = pp[S + y0 + dy:S + y1 + dy, S + x0 + dx:S + x1 + dx]
            c = cur[y0:y1, x0:x1]
            a1, a2 = c[..., 3] > 0, sh[..., 3] > 0
            d = (a1 != a2) | (a1 & (np.abs(c[..., :3].astype(np.int16) - sh[..., :3]).sum(-1) > 40))
            mask[y0:y1, x0:x1] |= d
    if return_rigid:
        return mask, offs, rigid_px
    return mask, offs


def stabilize(frames: list, threshold: float = 0.16, search: int = 3, ref: str = "chain") -> int:
    """Temporal clean-up for frames that are mostly the same drawing (idle, rocking,
    walk upper body). Each small block of a frame is lined up with the previous frame
    (the same block matching frame_changes uses, so a rocking torso and planted feet
    both line up); every pixel whose colour is within `threshold` of the pixel it
    lines up with takes that pixel's colour. Shades that flipped between near-equal
    palette colours stop flickering; real changes (a moving limb, skin vs hair) stay.
    ref="chain": each frame against the one before (attacks); ref="loop": the same, plus
    the seam from the last frame back to the first (idles, walks); ref="first": every
    frame against frame 1.
    frames: RGBA float arrays of the same size, changed in place. Returns pixels fixed."""
    fixed = 0
    w = np.array([2.0, 4.0, 3.0]) / 9
    mode = ref
    n = len(frames)
    if mode == "loop":   # chain, close the loop (first frame vs last), chain again
        pairs = [(i - 1, i) for i in range(1, n)] + [(n - 1, 0)] + [(i - 1, i) for i in range(1, n)]
    elif mode == "first":
        pairs = [(0, i) for i in range(1, n)]
    else:
        pairs = [(i - 1, i) for i in range(1, n)]
    for a, b in pairs:
        ref, cur = frames[a], frames[b]
        to8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
        _, offs, rigid_px = frame_changes(to8(ref), to8(cur), search=search, return_rigid=True)
        H, W = cur.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        sy = np.clip(yy + offs[..., 0], 0, H - 1)
        sx = np.clip(xx + offs[..., 1], 0, W - 1)
        sh = ref[sy, sx]
        both = (sh[..., 3] > 0.5) & (cur[..., 3] > 0.5)
        d = np.sqrt((((cur[..., :3] - sh[..., :3]) ** 2) * w).sum(-1))
        # only where that part of the body moved as one piece: a bending leg is redrawn
        # for real, and copying shades into it would speckle it
        take = both & rigid_px & (d > 1e-6) & (d < threshold)
        cur[take, :3] = sh[take, :3]
        fixed += int(take.sum())
    return fixed
