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


def native_pose(crop, g, mm, inner=0.5, face_detail=True):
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
    return big[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]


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

