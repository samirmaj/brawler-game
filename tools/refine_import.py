"""Refined import, built step by step and judged with sprite_score.py.

    python tools/refine_import.py ally_v2 idle            # render into <fighter>/_lab/idle_fill.png
    python tools/sprite_score.py ally_v2 idle --also "ally_v2:_import/idle.png" "ally_v2:_lab/idle_fill.png"

Phase 2 - fill by material and tone. The current import's geometry is kept (same
silhouette, same placement, same line pixels, same patched face), but every area pixel is
re-coloured from the reference analysis instead of a median of source pixels:

  material  the most common material in the pixel's footprint on the reference (lines
            left out), so a pixel can't take a colour from the wrong material
  tone      the most common tone level of that material in the footprint (majority, not
            median), so a cell that is 60% base and 40% shadow becomes base
  colour    the palette colour the reference uses most for that material and tone

Nothing in the fighter changes: output goes to content/characters/<f>/_lab/ (not in git).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sprite_score as ss  # noqa: E402
from import_sprites import find_fighter  # noqa: E402

NT = 10                                      # tone slots per material (LINE_TONE = 9)


def colour_table(refs, mm):
    """(material, tone) -> palette index the reference uses most for it."""
    counts = {}
    for p in refs:
        m = p["solid"] & (p["lab"] >= 0) & (p["tone"] >= 0)
        key = p["lab"][m] * NT + p["tone"][m]
        for k, i in zip(key.tolist(), p["idx"][m].tolist()):
            counts.setdefault(k, {}).setdefault(i, 0)
            counts[k][i] += 1
    return {k: max(v, key=v.get) for k, v in counts.items()}


def footprint_votes(ref, oy, ox, cell, shape):
    """Per sprite pixel: counts of (material*NT + tone) over all source pixels in its footprint."""
    H, W = ref["solid"].shape
    ys, xs = np.nonzero(ref["solid"] & (ref["lab"] >= 0) & (ref["tone"] >= 0))
    gy = np.floor((ys - oy) / cell).astype(int)
    gx = np.floor((xs - ox) / cell).astype(int)
    ok = (gy >= 0) & (gy < shape[0]) & (gx >= 0) & (gx < shape[1])
    key = ref["lab"][ys[ok], xs[ok]] * NT + ref["tone"][ys[ok], xs[ok]]
    nk = int(key.max()) + 1 if key.size else 1
    votes = np.zeros((shape[0], shape[1], nk), np.int32)
    np.add.at(votes, (gy[ok], gx[ok], key), 1)
    return votes


def face_mask(folder, frames, shape):
    """The patched face box of every frame (moves with the top of the head), kept as it is."""
    fp = folder / "face_parts.json"
    out = [np.zeros(shape, bool) for _ in frames]
    if not fp.exists():
        return out
    x, y, w, h = json.loads(fp.read_text(encoding="utf-8"))["parts"]["face"]
    tops = [np.nonzero((f[..., 3] > 0).any(1))[0][0] for f in frames]
    for i, f in enumerate(frames):
        dy = tops[i] - tops[0]
        out[i][max(0, y + dy - 1):y + dy + h + 1, max(0, x - 1):x + w + 1] = True
    return out


def render_fill(frame, ref, mm, levels, cell, table, keep):
    a = frame[..., 3] > 0
    s, oy, ox = ss.register(a, ref, cell)
    rgb = frame[..., :3].astype(np.float32) / 255
    lum = rgb @ ss.LUM
    lines = ss.line_mask(lum, a, radius=2)
    votes = footprint_votes(ref, oy, ox, cell, a.shape)
    area_votes = votes.copy()
    area_votes[..., ss.LINE_TONE::NT] = 0          # areas are decided without the reference's lines
    best = area_votes.argmax(-1)
    has = area_votes.max(-1) > 0
    out = frame.copy()
    pal8 = mm.pal8
    # minimal change: a pixel whose material and tone already agree with the reference keeps
    # its own colour (the jacket's blue/grey leather highlights stay); only wrong ones change
    cur_lab = mm.label(mm.palette_index(rgb, a), radius=2)
    cur_tone = ss.tone_of(lum, cur_lab, levels, lines)
    agree = (cur_lab * NT + cur_tone) == best
    target = a & ~lines & ~keep & has & ~agree
    changed = 0
    for y, x in zip(*np.nonzero(target)):
        k = int(best[y, x])
        i = table.get(k)
        if i is None:
            continue
        c = pal8[i]
        if (out[y, x, :3] != c).any():
            out[y, x, :3] = c
            changed += 1
    return out, changed, s


N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def _nb(m, dy, dx):
    p = np.pad(m, 1)
    return p[1 + dy:1 + dy + m.shape[0], 1 + dx:1 + dx + m.shape[1]]


def inner_lines_on_grid(ref, oy, ox, cell, shape, g):
    """Reference centre lines that are NOT the silhouette outline, rasterised 1 px wide."""
    from scipy import ndimage
    dist = ndimage.distance_transform_edt(ref["solid"])
    sk = ref["skel"] & (dist > 1.2 * g)          # more than ~one Codex pixel inside the edge
    ys, xs = np.nonzero(sk)
    gy = np.floor((ys - oy) / cell).astype(int)
    gx = np.floor((xs - ox) / cell).astype(int)
    ok = (gy >= 0) & (gy < shape[0]) & (gx >= 0) & (gx < shape[1])
    out = np.zeros(shape, bool)
    out[gy[ok], gx[ok]] = True
    return out


def pixel_perfect(line, fixed):
    """Remove the corner pixel of every L (a pixel with one straight neighbour up/down and one
    left/right, and no other line neighbours): the line stays 8-connected, 1 px wide."""
    line = line.copy()
    removed = 0
    for parity in (0, 1):                         # checkerboard passes: never remove both of a pair
        n8 = sum(_nb(line, dy, dx).astype(int) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
        v = _nb(line, -1, 0) | _nb(line, 1, 0)
        h = _nb(line, 0, -1) | _nb(line, 0, 1)
        yy, xx = np.indices(line.shape)
        corner = line & ~fixed & v & h & (n8 == 2) & ((yy + xx) % 2 == parity)
        line &= ~corner
        removed += int(corner.sum())
    return line, removed


def edge_colours(refs, mm, g):
    """material -> palette index the reference uses most on its outer outline (dark pixels
    within one Codex pixel of the silhouette edge)."""
    from scipy import ndimage
    counts = {}
    for p in refs:
        dist = ndimage.distance_transform_edt(p["solid"])
        m = p["solid"] & (dist <= g) & (p["lum"] < 0.3) & (p["lab"] >= 0)
        for lab_, i in zip(p["lab"][m].tolist(), p["idx"][m].tolist()):
            counts.setdefault(lab_, {}).setdefault(i, 0)
            counts[lab_][i] += 1
    return {k: max(v, key=v.get) for k, v in counts.items()}


def render_lines(frame, ref, mm, cell, table, keep, g, edge_col, levels):
    """Phase 3: 1-px silhouette outline + 1-px inner lines from the reference; the rest of
    today's thick line pixels become area colour."""
    a = frame[..., 3] > 0
    s, oy, ox = ss.register(a, ref, cell)
    rgb = frame[..., :3].astype(np.float32) / 255
    lum = rgb @ ss.LUM
    old_lines = ss.line_mask(lum, a, radius=2)
    ring = a & ~(_nb(a, -1, 0) & _nb(a, 1, 0) & _nb(a, 0, -1) & _nb(a, 0, 1))
    # silhouette corners: the corner pixel of an L in the outline goes, the outline steps diagonally
    ring_pp, ring_corners = pixel_perfect(ring, np.zeros_like(ring))
    cut = ring & ~ring_pp & ~keep
    a = a & ~cut
    ring = ring & ~cut
    inner = inner_lines_on_grid(ref, oy, ox, cell, a.shape, g) & a & ~ring
    inner, corners = pixel_perfect(inner, ring)
    new_lines = ring | inner
    votes = footprint_votes(ref, oy, ox, cell, a.shape)
    nk = votes.shape[-1]
    mat_votes = np.stack([votes[..., m * NT:min(nk, (m + 1) * NT)].sum(-1) for m in range(len(mm.names))], -1)
    mat = np.where(mat_votes.max(-1) > 0, mat_votes.argmax(-1), -1)
    area_votes = votes.copy()
    area_votes[..., ss.LINE_TONE::NT] = 0
    area_best = np.where(area_votes.max(-1) > 0, area_votes.argmax(-1), -1)
    out = frame.copy()
    out[cut] = 0
    dark = lum < 0.25
    n_line = n_area = 0
    darkest = int(np.argmin(mm.pal @ ss.LUM))
    # 1) new line pixels that aren't dark yet: outline colour (silhouette) or the reference's
    #    line colour for that material (inner lines)
    for y, x in zip(*np.nonzero(new_lines & ~dark & ~keep)):
        m = mat[y, x]
        if ring[y, x]:
            i = edge_col.get(m, darkest) if m >= 0 else darkest
            if mm.pal[i] @ ss.LUM > 0.25:          # the silhouette outline is always truly dark
                i = darkest
        else:
            i = table.get(m * NT + ss.LINE_TONE) if m >= 0 else None
            i = darkest if i is None else i
        out[y, x, :3] = mm.pal8[i]
        n_line += 1
    # 2) the doubled half of today's thick lines (dark pixels right next to a new 1-px line,
    #    on its inner side) becomes area colour; dark creases elsewhere are shading and stay
    near_new = np.zeros_like(new_lines)
    for dy, dx in N4:
        near_new |= _nb(new_lines, dy, dx)
    # dark materials (the jacket, the gloves) are left alone: their rim is shading, and a dark
    # fill next to a dark line doesn't read as a thick line
    dark_mat = [mi for mi, c in levels.items() if np.median(c) < 0.2]
    thin = old_lines & ~new_lines & near_new & a & ~keep & ~np.isin(mat, dark_mat)
    for y, x in zip(*np.nonzero(thin)):
        k = area_best[y, x]
        i = table.get(int(k)) if k >= 0 else None
        if i is None:                             # footprint is all line: copy the nearest area neighbour
            cand = [out[y + dy, x + dx, :3] for dy, dx in N4
                    if 0 <= y + dy < a.shape[0] and 0 <= x + dx < a.shape[1]
                    and a[y + dy, x + dx] and not new_lines[y + dy, x + dx] and not old_lines[y + dy, x + dx]]
            if not cand:
                continue
            out[y, x, :3] = max(cand, key=lambda c: (c.astype(int) @ [299, 587, 114]))
        else:
            out[y, x, :3] = mm.pal8[i]
        n_area += 1
    return out, n_line, n_area, corners + ring_corners


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("animation")
    ap.add_argument("--source", default="_import", help="which sheet to start from: _import (default) or 'final'")
    args = ap.parse_args()
    folder = find_fighter(args.fighter)
    ss.mm_folder = folder
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    a = raw["animations"][args.animation]
    fw = raw["frame_size"][0]
    rec = ss.recipe_for(folder, args.animation)
    mm = ss.MaterialModel(folder)
    refs, g, levels = ss.analyse_reference(rec["sheet"], mm)
    cell = g / rec["detail"] / rec["size"]
    table = colour_table(refs, mm)
    edge_col = edge_colours(refs, mm, g)
    src = folder / ("_import" if args.source == "_import" else "") / a["file"]
    sheet = np.asarray(Image.open(src).convert("RGBA"))
    frames = [sheet[:, i * fw:(i + 1) * fw] for i in range(a["frames"])]
    keep = face_mask(folder, frames, frames[0].shape[:2])
    out, out_l = [], []
    for i, (f, ref) in enumerate(zip(frames, refs)):
        r, n, s = render_fill(f, ref, mm, levels, cell, table, keep[i])
        out.append(r)
        rl, nl, na, nc = render_lines(r, ref, mm, cell, table, keep[i], g, edge_col, levels)
        out_l.append(rl)
        print(f"  frame {i + 1}: fill {n} px recoloured; lines: {nl} px drawn, {na} thick-line px "
              f"turned to area, {nc} doubled corners removed")
    lab = folder / "_lab"
    lab.mkdir(exist_ok=True)
    for name, fr in (("fill", out), ("lines", out_l)):
        p = lab / f"{args.animation}_{name}.png"
        Image.fromarray(np.concatenate(fr, 1), "RGBA").save(p)
        print("wrote", p)


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------------- native grid

def _grid_votes(crop, g, mm, px, py, inner, sub):
    """Most common palette colour in the middle of every cell of a grid of g/sub source px,
    phase (px, py). Returns (labels with n_pal = empty, cy0, cx0)."""
    rgb, a = crop[..., :3], crop[..., 3]
    solid = a > 0.5
    H, W = solid.shape
    idx = mm.palette_index(rgb, solid)
    gg = g / sub
    fy = (np.arange(H) - py) / gg
    fx = (np.arange(W) - px) / gg
    cy, cx = np.floor(fy).astype(int), np.floor(fx).astype(int)
    lo, hi = (1 - inner) / 2, (1 + inner) / 2
    keep = (((fy % 1) >= lo) & ((fy % 1) < hi))[:, None] & (((fx % 1) >= lo) & ((fx % 1) < hi))[None, :]
    cy0, cx0 = cy.min(), cx.min()
    nh, nw = cy.max() - cy0 + 1, cx.max() - cx0 + 1
    ys, xs = np.nonzero(keep)
    n_pal = len(mm.pal8)
    votes = np.zeros((nh, nw, n_pal + 1), np.int32)
    np.add.at(votes, (cy[ys] - cy0, cx[xs] - cx0, np.where(solid[ys, xs], idx[ys, xs], n_pal)), 1)
    return votes.argmax(-1), cy0, cx0


def native_pose(crop, g, mm, inner=0.5, face_detail=True, return_face=False):
    """The reference pose on its own pixel grid: one sprite pixel per Codex pixel. Each cell
    takes the most common palette colour of its middle (the blurred cell borders are left
    out); a cell is solid when most of its middle is."""
    rgb, a = crop[..., :3], crop[..., 3]
    solid = a > 0.5
    lum = rgb @ ss.LUM * solid + (~solid) * -1
    px = ss.pixelart._phase(np.append(np.abs(np.diff(lum, axis=1)).sum(0), 0), g)
    py = ss.pixelart._phase(np.append(np.abs(np.diff(lum, axis=0)).sum(1), 0), g)
    H, W = solid.shape
    idx = mm.palette_index(rgb, solid)
    fy = ((np.arange(H) - py) / g)
    fx = ((np.arange(W) - px) / g)
    cy, cx = np.floor(fy).astype(int), np.floor(fx).astype(int)
    lo, hi = (1 - inner) / 2, (1 + inner) / 2
    my = ((fy % 1) >= lo) & ((fy % 1) < hi)
    mx = ((fx % 1) >= lo) & ((fx % 1) < hi)
    keep = my[:, None] & mx[None, :]
    cy0, cx0 = cy.min(), cx.min()
    nh, nw = cy.max() - cy0 + 1, cx.max() - cx0 + 1
    ys, xs = np.nonzero(keep)
    gy, gx = cy[ys] - cy0, cx[xs] - cx0
    n_pal = len(mm.pal8)
    votes = np.zeros((nh, nw, n_pal + 1), np.int32)
    v = np.where(solid[ys, xs], idx[ys, xs], n_pal)          # n_pal = "empty"
    np.add.at(votes, (gy, gx, v), 1)
    best = votes.argmax(-1)
    out = np.zeros((nh, nw, 4), np.uint8)
    on = best < n_pal
    out[on, :3] = mm.pal8[best[on]]
    out[on, 3] = 255
    # the silhouette is always closed by a dark outline (Codex's outline sometimes sits half a
    # cell off the grid, so a cell's middle lands on the fill colour)
    nb = lambda m, dy, dx: np.pad(m, 1)[1 + dy:1 + dy + m.shape[0], 1 + dx:1 + dx + m.shape[1]]  # noqa: E731
    ring = on & ~(nb(on, -1, 0) & nb(on, 1, 0) & nb(on, 0, -1) & nb(on, 0, 1))
    lum8 = out[..., :3].astype(np.float32) @ ss.LUM / 255
    darkest = mm.pal8[int(np.argmin(mm.pal @ ss.LUM))]
    out[ring & (lum8 > 0.25), :3] = darkest
    big = np.repeat(np.repeat(out, 2, 0), 2, 1)
    if face_detail:
        # the face: half-cell detail (eyes, brows, mouth), nested exactly inside the 2x2 blocks
        half, hy0, hx0 = _grid_votes(crop, g, mm, px, py, inner, 2)
        lab = mm.label(np.where(best < n_pal, best, -1), radius=2)
        skin = mm.names.index("skin") if "skin" in mm.names else -1
        top = np.nonzero(on.any(1))[0][0]
        face = (lab == skin)
        face[top + int(0.3 * (np.nonzero(on.any(1))[0][-1] - top)):] = False
        from scipy import ndimage
        face = ndimage.binary_dilation(face, iterations=1) & on & ~ring
        fb = np.repeat(np.repeat(face, 2, 0), 2, 1)
        oy, ox = (cy0 * 2 - hy0), (cx0 * 2 - hx0)          # native cell -> its 2x2 half cells
        H2, W2 = big.shape[:2]
        sub = np.full((H2, W2), len(mm.pal8))
        ys_, xs_ = np.nonzero(np.ones((H2, W2), bool))
        hy, hx = ys_ + oy, xs_ + ox
        okk = (hy >= 0) & (hy < half.shape[0]) & (hx >= 0) & (hx < half.shape[1])
        sub[ys_[okk], xs_[okk]] = half[hy[okk], hx[okk]]
        use = fb & (sub < len(mm.pal8))
        big[use, :3] = mm.pal8[sub[use]]
    ys2, xs2 = np.nonzero(big[..., 3] > 0)
    out_big = big[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]
    if return_face:
        fm = fb if face_detail else np.zeros(big.shape[:2], bool)
        return out_big, fm[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]
    return out_big


def native_sheets(folder, anim, scales=(1, 2)):
    from import_sprites import placements
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    fw, fh = raw["frame_size"]
    anchor = raw.get("anchor", [fw // 2, fh - 8])
    rec = ss.recipe_for(folder, anim)
    mm = ss.MaterialModel(folder)
    src = np.asarray(Image.open(rec["sheet"]).convert("RGBA")).astype(np.float32) / 255
    k, _ = ss.remove_background(src, None, 0.25, despill=False)
    k[..., 3] = ss.clean_specks(k[..., 3])
    crops = []
    for (r0, r1, c0, c1), own in ss.detect_frames(k[..., 3], None):
        c = k[r0:r1, c0:c1].copy()
        if own is not None:
            c[..., 3] *= own
        crops.append(c)
    g = float(np.median([ss.pixelart.detect_pixel_size(c) for c in crops]))
    poses2 = [native_pose(c, g, mm) for c in crops]            # 2x, face at half-cell detail
    poses1 = [p[::2, ::2] for p in [native_pose(c, g, mm, face_detail=False) for c in crops]]
    out = {}
    for s in scales:
        big = poses2 if s == 2 else [np.repeat(np.repeat(p, s, 0), s, 1) for p in poses1]
        fl = [b.astype(np.float32) / 255 for b in big]
        pos = placements(fl, anchor, "feet")
        cells = []
        for b, (ox, oy) in zip(big, pos):
            cell = np.zeros((fh, fw, 4), np.uint8)
            h, w = b.shape[:2]
            x0, y0 = max(0, ox), max(0, oy)
            x1, y1 = min(fw, ox + w), min(fh, oy + h)
            cell[y0:y1, x0:x1] = b[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
            cells.append(cell)
        out[s] = (np.concatenate(cells, 1), [p.shape for p in big])
    return out, g



def drop_detached(pose, gap=2):
    """Keep the figure and whatever is within `gap` px of it; drop loose slivers (a cell
    border or a piece of the neighbouring pose that came along with the crop)."""
    from scipy import ndimage
    a = pose[..., 3] > 0
    # 1-px straight lines with nothing on either side (a faint cell-divider line of the
    # sheet that survived keying): no sprite outline looks like that
    for axis in (0, 1):
        side = (_nb(a, 0, -1) | _nb(a, 0, 1)) if axis == 0 else (_nb(a, -1, 0) | _nb(a, 1, 0))
        thin = a & ~side
        lab_t, nt = ndimage.label(thin, structure=np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]]) if axis == 0
                                  else np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]]))
        if nt:
            sizes = ndimage.sum(thin, lab_t, range(1, nt + 1))
            a &= ~np.isin(lab_t, 1 + np.nonzero(sizes >= 8)[0])
    pose = pose.copy()
    pose[~a] = 0
    lab, n = ndimage.label(a, structure=np.ones((3, 3)))
    if n <= 1:
        return pose
    sizes = ndimage.sum(a, lab, range(1, n + 1))
    main = lab == 1 + int(np.argmax(sizes))
    near = ndimage.binary_dilation(main, iterations=gap)
    keep = main.copy()
    for j in range(1, n + 1):
        part = lab == j
        if (part & near).any():
            keep |= part
    out = pose.copy()
    out[~keep] = 0
    return out


def native_frames(folder, anim):
    """The animation's reference poses on their own grid (1 px per Codex pixel), each placed
    in a frame of half the game frame size with its feet on the half-size anchor.
    Returns (uint8 frames, g, (fw2, fh2), anchor2)."""
    from import_sprites import placements
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    fw, fh = raw["frame_size"]
    ax, ay = raw.get("anchor", [fw // 2, fh - 8])
    fw2, fh2, anchor2 = fw // 2, fh // 2, (ax // 2, ay // 2)
    rec = ss.recipe_for(folder, anim)
    mm = ss.MaterialModel(folder)
    src = np.asarray(Image.open(rec["sheet"]).convert("RGBA")).astype(np.float32) / 255
    k, _ = ss.remove_background(src, None, 0.25, despill=False)
    k[..., 3] = ss.clean_specks(k[..., 3])
    crops = []
    for (r0, r1, c0, c1), own in ss.detect_frames(k[..., 3], None):
        c = k[r0:r1, c0:c1].copy()
        if own is not None:
            c[..., 3] *= own
        crops.append(c)
    g = float(np.median([ss.pixelart.detect_pixel_size(c) for c in crops]))
    poses = [drop_detached(native_pose(c, g, mm, face_detail=False)[::2, ::2]) for c in crops]
    pos = placements([p.astype(np.float32) / 255 for p in poses], anchor2, "feet")
    out = []
    for p, (ox, oy) in zip(poses, pos):
        cell = np.zeros((fh2, fw2, 4), np.uint8)
        h, w = p.shape[:2]
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(fw2, ox + w), min(fh2, oy + h)
        cell[y0:y1, x0:x1] = p[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        out.append(cell)
    return out, g, (fw2, fh2), anchor2


LAB_RULES = {
    # cool (bluish) greys read as jeans blue next to the hood's warm greys: inside the hoodie
    # they become the nearest warm hoodie shade. Lab-only for now: color_rules.json also drives
    # rebuilds of the current fighter, which stays as it is until native replaces it.
    "drop_from": {"hoodie": ["#76767f", "#858e9a"]},
    "rules": [{"in": "hoodie", "from": "#76767f", "to": "nearest"},
              {"in": "hoodie", "from": "#858e9a", "to": "nearest"}],
}


def recolor_in_material(frame, folder, mm_rules=None):
    """LAB_RULES with a wider context than color_rules.apply_rules: a pixel's material is the
    one most unambiguous colours in a 7x7 window around it belong to (outline colours and the
    dropped colours don't vote), so small clusters next to the outline are caught too."""
    data = lab_rules(folder)
    import color_rules
    mats = color_rules.Materials(data)
    a = frame[..., 3] > 0
    key = np.where(a, (frame[..., 0].astype(np.int64) << 16) | (frame[..., 1].astype(np.int64) << 8)
                   | frame[..., 2], -1)
    from scipy import ndimage
    votes = np.stack([ndimage.uniform_filter(np.isin(key, list(mats.cols[m])).astype(np.float32), 7)
                      for m in mats.names], -1)
    ctx = np.where(votes.max(-1) > 0, votes.argmax(-1), -1)
    n = 0
    for r in data["rules"]:
        if r["in"] not in mats.names:
            continue
        mi = mats.names.index(r["in"])
        sel = a & (ctx == mi) & (key == color_rules.kint(r["from"]))
        if not sel.any():
            continue
        ramp = mats.rgb[r["in"]]
        if r["to"] == "nearest":
            px = frame[sel][:, :3].astype(np.float32)
            d = (((px[:, None] - ramp[None]) ** 2) * np.array([2.0, 4.0, 3.0])).sum(-1)
            frame[sel, :3] = ramp[d.argmin(1)].astype(np.uint8)
        else:
            frame[sel, :3] = color_rules.unhex(r["to"])
        n += int(sel.sum())
    return n


def lab_rules(folder):
    import copy
    import color_rules
    data = copy.deepcopy(color_rules.load(folder))
    for m, cols in LAB_RULES["drop_from"].items():
        data["materials"][m] = [c for c in data["materials"][m] if c not in cols]
    data["rules"] = list(data.get("rules", [])) + LAB_RULES["rules"]
    return data


def native_stable(folder, anim, lock_below=None, stabilize="loop", despeckle=False, min_share=4, final=False,
                  recolor=False):
    """Native frames -> stabilize (on the native grid) -> optional leg lock (consensus below
    a row, in native rows) -> exact 2x. Returns (2x sheet uint8, stats)."""
    import lock_region
    frames, g, (fw2, fh2), _ = native_frames(folder, anim)
    stats = {}
    if recolor:
        stats["recoloured"] = sum(recolor_in_material(f, folder) for f in frames)
    if despeckle:
        mm = ss.MaterialModel(folder)
        rec = ss.recipe_for(folder, anim)
        _, _, levels = ss.analyse_reference(rec["sheet"], mm)
        stats["despeckled"] = sum(native_despeckle(f, mm, levels=levels, min_share=min_share) for f in frames)
    if stabilize:
        fl = [f.astype(np.float32) / 255 for f in frames]
        stats["stabilized"] = ss.pixelart.stabilize(fl, ref=stabilize)
        frames = [(np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8) for f in fl]
        for f in frames:                      # stabilize works on colours only: keep alpha binary
            f[..., 3] = np.where(f[..., 3] > 127, 255, 0)
    if lock_below:
        region = lock_region.consensus(frames, lock_below)
        region, rm, fill, rec = lock_region.clean(region, frames[0][lock_below - 1])
        for f in frames:
            f[lock_below:] = region
        stats["lock"] = (rm, fill, rec)
    if recolor:                               # stabilize can copy the colours back in
        stats["recoloured_final"] = sum(recolor_in_material(f, folder) for f in frames)
    if despeckle and final:                   # stabilize can copy dots back in: clean once more
        stats["despeckled_final"] = sum(native_despeckle(f, mm, levels=levels, min_share=min_share) for f in frames)
    big = [np.repeat(np.repeat(f, 2, 0), 2, 1) for f in frames]
    return np.concatenate(big, 1), stats


N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def native_despeckle(frame, mm, skip=("jacket",), passes=2, min_share=4, levels=None):
    """Single-pixel tone dots on the native grid. A pixel whose exact colour none of its 8
    neighbours has takes the colour most neighbours share (at least min_share of 8).
    Kept: the silhouette outline, dark pixels that connect to other dark pixels (lines),
    materials in `skip` (the jacket's leather highlights) and the face features (skin area
    in the top 40% of the figure). Changes frame (uint8) in place; returns pixels changed."""
    from scipy import ndimage
    a = frame[..., 3] > 0
    if not a.any():
        return 0
    H, W = a.shape
    ring = a & ~(_nb(a, -1, 0) & _nb(a, 1, 0) & _nb(a, 0, -1) & _nb(a, 0, 1))
    rows = np.nonzero(a.any(1))[0]
    top, bot = rows[0], rows[-1]
    changed = 0
    for _ in range(passes):
        rgb = frame[..., :3]
        key = np.where(a, (rgb[..., 0].astype(np.int64) << 16) | (rgb[..., 1].astype(np.int64) << 8) | rgb[..., 2], -1)
        lab = mm.label(mm.palette_index(rgb.astype(np.float32) / 255, a), radius=2)
        lum = rgb.astype(np.float32) @ ss.LUM / 255
        dark = a & (lum < 0.25)
        face = np.zeros_like(a)
        if "skin" in mm.names:
            face = (lab == mm.names.index("skin"))
            face[top + int(0.4 * (bot - top)):] = False
            face = ndimage.binary_dilation(face, iterations=1)
        skipm = np.isin(lab, [mm.names.index(s) for s in skip if s in mm.names])
        pk = np.pad(key, 1, constant_values=-1)
        nbk = np.stack([pk[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy, dx in N8])
        if levels is not None:
            # compare tone levels (material + shadow/base/highlight), not exact colours: areas
            # are often a mix of near-identical shades, so exact colours rarely form a majority
            tone = ss.tone_of(lum, lab, levels)
            tkey = np.where(a & (lab >= 0), lab * 10 + np.maximum(tone, 0), -1)
            pt = np.pad(tkey, 1, constant_values=-1)
            nbt = np.stack([pt[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy, dx in N8])
            alone = a & (tkey >= 0) & ~(nbt == tkey).any(0)
        else:
            nbt, tkey = None, None
            alone = a & ~(nbk == key).any(0)
        dark_nb = sum(_nb(dark, dy, dx).astype(int) for dy, dx in N8)
        cand = alone & ~ring & ~face & ~skipm & ~(dark & (dark_nb >= 1))
        n = 0
        for y, x in zip(*np.nonzero(cand)):
            v = (nbt if nbt is not None else nbk)[:, y, x]
            ok = v >= 0
            if not ok.any():
                continue
            vals, cnt = np.unique(v[ok], return_counts=True)
            if cnt.max() < min_share:
                continue
            win = vals[cnt.argmax()]
            # the colour: the most common exact colour among the neighbours of the winning level
            cols = nbk[:, y, x][ok & (v == win)]
            cv, cc = np.unique(cols, return_counts=True)
            k = int(cv[cc.argmax()])
            frame[y, x, :3] = ((k >> 16) & 255, (k >> 8) & 255, k & 255)
            n += 1
        changed += n
        if not n:
            break
    return changed



# ----------------------------------------------------------------------------- face

def face_mask_2x(frame2x, mm):
    """Face area of a 2x native frame: skin in the top 30% of the figure, grown by one native
    pixel (takes in eyes, brows and mouth), the silhouette outline left out."""
    from scipy import ndimage
    f = frame2x[::2, ::2]
    a = f[..., 3] > 0
    if not a.any():
        return np.zeros(frame2x.shape[:2], bool)
    lab = mm.label(mm.palette_index(f[..., :3].astype(np.float32) / 255, a), radius=2)
    rows = np.nonzero(a.any(1))[0]
    face = lab == mm.names.index("skin")
    face[rows[0] + int(0.3 * (rows[-1] - rows[0])):] = False
    ring = a & ~(_nb(a, -1, 0) & _nb(a, 1, 0) & _nb(a, 0, -1) & _nb(a, 0, 1))
    face = ndimage.binary_dilation(face, iterations=1) & a & ~ring
    return np.repeat(np.repeat(face, 2, 0), 2, 1)


def face_source(sheet_path, pose_index, mm):
    """A pose of a reference sheet at 2x with its face at half-cell detail + the face mask."""
    src = np.asarray(Image.open(sheet_path).convert("RGBA")).astype(np.float32) / 255
    k, _ = ss.remove_background(src, None, 0.25, despill=False)
    k[..., 3] = ss.clean_specks(k[..., 3])
    boxes = ss.detect_frames(k[..., 3], None)
    (r0, r1, c0, c1), own = boxes[pose_index]
    c = k[r0:r1, c0:c1].copy()
    if own is not None:
        c[..., 3] *= own
    g = ss.pixelart.detect_pixel_size(c)
    big, fm = native_pose(c, g, mm, face_detail=True, return_face=True)
    return big, fm


def paste_face(frame2x, src, src_mask, mm, search=12):
    """Put the source face on the frame: shift (in whole native pixels, so the 2x2 blocks
    stay on the grid) that best overlaps the two face areas, then copy the source face pixels
    that land on the figure (not on its outline)."""
    tgt_mask = face_mask_2x(frame2x, mm)
    if not tgt_mask.any() or not src_mask.any():
        return frame2x, 0
    ty, tx = np.nonzero(tgt_mask)
    sy, sx = np.nonzero(src_mask)
    base_dy, base_dx = int(ty.mean() - sy.mean()) // 2 * 2, int(tx.mean() - sx.mean()) // 2 * 2
    H, W = frame2x.shape[:2]
    best = None
    for dy in range(base_dy - search, base_dy + search + 1, 2):
        for dx in range(base_dx - search, base_dx + search + 1, 2):
            yy, xx = sy + dy, sx + dx
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            hit = tgt_mask[yy[ok], xx[ok]].sum()
            score = hit - 0.5 * (ok.sum() - hit)
            if best is None or score > best[0]:
                best = (score, dy, dx)
    _, dy, dx = best
    a = frame2x[..., 3] > 0
    out = frame2x.copy()
    yy, xx = sy + dy, sx + dx
    ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    yy, xx, s_y, s_x = yy[ok], xx[ok], sy[ok], sx[ok]
    on = a[yy, xx] & (src[s_y, s_x, 3] > 0)
    nat = frame2x[::2, ::2, 3] > 0
    ring_n = nat & ~(_nb(nat, -1, 0) & _nb(nat, 1, 0) & _nb(nat, 0, -1) & _nb(nat, 0, 1))
    ring = np.repeat(np.repeat(ring_n, 2, 0), 2, 1)
    on &= ~ring[yy, xx]
    out[yy[on], xx[on], :3] = src[s_y[on], s_x[on], :3]
    return out, int(on.sum())


# ----------------------------------------------------------------------------- reference palette

RAMP_SIZES = {"hoodie": 4, "hair": 3, "skin": 4, "jacket": 5, "jeans": 4, "shoes": 3, "soles": 3}
OUTLINE_LUM = 0.13          # cells darker than this are outline, whatever material they border


def _cells(crop, g, inner=0.5):
    """Median colour of the middle of every cell of the reference's own grid.
    Returns (rgb (h,w,3) float, solid (h,w) bool)."""
    rgb, a = crop[..., :3], crop[..., 3]
    solid = a > 0.5
    lum = rgb @ ss.LUM * solid + (~solid) * -1
    px = ss.pixelart._phase(np.append(np.abs(np.diff(lum, axis=1)).sum(0), 0), g)
    py = ss.pixelart._phase(np.append(np.abs(np.diff(lum, axis=0)).sum(1), 0), g)
    H, W = solid.shape
    fy, fx = (np.arange(H) - py) / g, (np.arange(W) - px) / g
    cy, cx = np.floor(fy).astype(int), np.floor(fx).astype(int)
    lo, hi = (1 - inner) / 2, (1 + inner) / 2
    keep = (((fy % 1) >= lo) & ((fy % 1) < hi))[:, None] & (((fx % 1) >= lo) & ((fx % 1) < hi))[None, :]
    cy0, cx0 = cy.min(), cx.min()
    nh, nw = cy.max() - cy0 + 1, cx.max() - cx0 + 1
    ys, xs = np.nonzero(keep)
    gy, gx = cy[ys] - cy0, cx[xs] - cx0
    idx = gy * nw + gx
    cnt = np.bincount(idx, minlength=nh * nw)
    sol = np.bincount(idx, weights=solid[ys, xs], minlength=nh * nw)
    out = np.zeros((nh * nw, 3))
    # median per cell via sorting (cells are small)
    order = np.lexsort((np.arange(len(idx)), idx))
    idx_s = idx[order]
    vals = rgb[ys, xs][order]
    sol_s = solid[ys, xs][order]
    bounds = np.flatnonzero(np.diff(idx_s)) + 1
    for seg in np.split(np.arange(len(idx_s)), bounds):
        if not len(seg):
            continue
        v = vals[seg][sol_s[seg]]
        if len(v):
            out[idx_s[seg[0]]] = np.median(v, 0)
    solid_c = (sol > cnt / 2) & (cnt > 0)
    return out.reshape(nh, nw, 3), solid_c.reshape(nh, nw)


def _cell_material(rgb, solid, mm):
    idx = mm.palette_index(rgb.astype(np.float32), solid)
    return mm.label(idx, radius=2)


def reference_palette(crops_g, mm, seed=0):
    """Per-material shade ramps from the reference cells themselves (k-means per material),
    plus 2 outline shades. crops_g: [(crop, g), ...]. Returns {material: (k,3) 0..1}."""
    from sklearn.cluster import KMeans
    per = {m: [] for m in mm.names}
    outl = []
    for crop, g in crops_g:
        rgb, solid = _cells(crop, g)
        lab = _cell_material(rgb, solid, mm)
        lum = rgb @ ss.LUM
        greenish = (rgb[..., 1] > rgb[..., 0] + 0.06) & (rgb[..., 1] > rgb[..., 2] + 0.06)   # key spill
        for mi, m in enumerate(mm.names):
            sel = solid & (lab == mi) & (lum >= OUTLINE_LUM) & ~greenish
            per[m].append(rgb[sel])
        outl.append(rgb[solid & (lum < OUTLINE_LUM)])
    ramps = {}
    for m, chunks in per.items():
        v = np.concatenate(chunks) if chunks else np.zeros((0, 3))
        k = min(RAMP_SIZES.get(m, 3), max(1, len(v) // 20))
        if len(v) < 5:
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(v)
        c = km.cluster_centers_
        ramps[m] = c[np.argsort(c @ ss.LUM)]
    v = np.concatenate(outl)
    km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(v)
    ramps["outline"] = km.cluster_centers_[np.argsort(km.cluster_centers_ @ ss.LUM)]
    return ramps


def native_pose_ramps(crop, g, mm, ramps, scale=2):
    """Native sampling with the reference palette: every cell takes the nearest shade of ITS
    material's ramp (outline cells: the outline shades), so no colour can cross materials.
    The silhouette is closed with the darker outline shade. Returns RGBA uint8 at `scale`."""
    rgb, solid = _cells(crop, g)
    lum = rgb @ ss.LUM
    # outline spurs: a thin, soft outline that straddles the grid leaves single outline-coloured
    # cells sticking out of the silhouette (the "spikes" on the knockout's hood). Hair strand
    # tips and fingers aren't outline-coloured, so they stay.
    # Fringe outside the outline: a soft JPEG edge can leave a second, blended row OUTSIDE the
    # real outline (only its darkest ends show against a background: "horns"). A non-outline
    # cell with the outside on one side and an outline cell right behind it on the opposite
    # side is such fringe. Both rules run until nothing changes.
    for _ in range(6):
        dark = solid & (lum < OUTLINE_LUM)
        fringe = np.zeros_like(solid)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            fringe |= solid & ~dark & ~_nb(solid, dy, dx) & _nb(dark, -dy, -dx)
        n4 = _nb(solid, -1, 0).astype(int) + _nb(solid, 1, 0) + _nb(solid, 0, -1) + _nb(solid, 0, 1)
        n8 = n4 + _nb(solid, -1, -1) + _nb(solid, -1, 1) + _nb(solid, 1, -1) + _nb(solid, 1, 1)
        spur = (dark & ((n4 <= 1) | (n8 <= 2))) | (solid & (n4 == 0))   # diagonal-only cells too
        if not (spur.any() or fringe.any()):
            break
        solid = solid & ~spur & ~fringe
    lab = _cell_material(rgb, solid, mm)
    out = np.zeros(rgb.shape[:2] + (4,), np.uint8)
    w = np.array([2.0, 4.0, 3.0])
    for mi, m in enumerate(mm.names + ["outline"]):
        if m == "outline":
            sel = solid & (lum < OUTLINE_LUM)
        else:
            sel = solid & (lab == mi) & (lum >= OUTLINE_LUM)
        if not sel.any() or m not in ramps:
            continue
        r = ramps[m]
        d = (((rgb[sel][:, None] - r[None]) ** 2) * w).sum(-1)
        out[sel, :3] = (r[d.argmin(1)] * 255 + 0.5).astype(np.uint8)
    out[solid, 3] = 255
    left = solid & (out[..., :3].sum(-1) == 0) & (lum >= OUTLINE_LUM)
    out[left, :3] = (rgb[left] * 255).astype(np.uint8)     # unlabelled cell: keep its own colour
    # every pixel touching the outside, also only diagonally, is outline (as the audit checks)
    ring = solid & ~(_nb(solid, -1, 0) & _nb(solid, 1, 0) & _nb(solid, 0, -1) & _nb(solid, 0, 1)
                     & _nb(solid, -1, -1) & _nb(solid, -1, 1) & _nb(solid, 1, -1) & _nb(solid, 1, 1))
    l8 = out[..., :3].astype(np.float32) @ ss.LUM / 255
    out[ring & (l8 > 0.25), :3] = (ramps["outline"][0] * 255 + 0.5).astype(np.uint8)
    out = drop_detached(out)
    ys, xs = np.nonzero(out[..., 3] > 0)
    out = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return np.repeat(np.repeat(out, scale, 0), scale, 1)
