"""How well does an imported sprite capture its AI reference? A scorecard + diagnostics.

    python tools/sprite_score.py ally_v2 idle                       # score the fighter's idle
    python tools/sprite_score.py ally_v2 idle --also ally_edit       # and other versions next to it
    python tools/sprite_score.py ally_v2 idle --also ally_v2:_import/idle.png  # a specific file

The reference sheet and the sampling (--detail / --size) come from the animation's import
recipe. For every pose the reference is analysed at full resolution:

  materials  which part each source pixel belongs to (hoodie, hair, skin, jacket, jeans,
             shoes, soles), from the palette and color_rules.json, ambiguous colours decided
             by their surroundings
  tones      per material, the reference's own brightness levels (shadow / base / highlight,
             the jacket gets 4) found by clustering that material's pixels
  lines      thin dark strokes (outline, eyes, mouth, seams) as 1-px centre lines

Each sprite frame is registered onto its reference pose (scale from the recipe, position
found by matching silhouettes), and scored:

  match     silhouette   overlap of sprite and reference outline (IoU)
            material     sprite pixels whose material is the reference's there
            tone         of those, pixels with the reference's tone level
            line recall  reference lines the sprite draws (within 1 px)
            line prec.   sprite line pixels with a reference line within 1 px
  quality   line width   line pixels per 1-px centre line pixel (1.00 = all lines 1 px)
            corners      doubled line corners per 100 line px (pixel-perfect: 0)
            stray        off-colour px per 1000 (color_rules.json)
            specks       single-pixel tone islands per 1000 px
            flicker      changed px between frames of still parts, per frame

Writes art_guides/<fighter>/score_<anim>.png (scorecard + one diagnostic row per version),
reference_<anim>.png (the analysis) and score_<anim>.json.
Diagnostic colours: red = wrong material, orange = wrong tone, cyan = reference line the
sprite misses, magenta = sprite line the reference doesn't have, yellow = tone speck.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.settings import GUIDES, ROOT  # noqa: E402
import pixelart  # noqa: E402
from import_sprites import clean_specks, detect_frames, find_fighter, remove_background  # noqa: E402

MAT_COLORS = {"hoodie": (200, 200, 205), "hair": (150, 80, 50), "skin": (250, 190, 150), "jacket": (70, 60, 110),
              "jeans": (80, 130, 220), "shoes": (200, 40, 50), "soles": (250, 240, 200), "?": (255, 0, 255)}
TONES = {"jacket": 4}
LUM = np.array([0.299, 0.587, 0.114])


def font(size):
    for f in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


# ----------------------------------------------------------------------------- materials

class MaterialModel:
    """Palette colour -> material(s), from color_rules.json. 'everywhere' colours (outline)
    get the material of their surroundings."""

    def __init__(self, folder):
        import color_rules
        data = color_rules.load(folder)
        if not data:
            sys.exit("no color_rules.json - run: python tools/color_rules.py <fighter> init")
        self.names = list(data["materials"])
        pal = pixelart.load_palette(folder)
        self.pal = pal if pal.max() <= 1 else pal / 255
        self.pal8 = (self.pal * 255 + 0.5).astype(int)
        key = lambda c: "#%02x%02x%02x" % tuple(c)  # noqa: E731
        self.cand = np.zeros((len(self.pal8), len(self.names)), bool)
        for i, c in enumerate(self.pal8):
            for mi, m in enumerate(self.names):
                self.cand[i, mi] = key(c) in data["materials"][m]
        self.every = np.array([key(c) in data.get("everywhere", []) for c in self.pal8])

    def palette_index(self, rgb, solid):
        """Nearest palette entry (family-locked, like the importer) for every solid pixel."""
        idx = np.full(solid.shape, -1)
        px = rgb[solid]
        d = pixelart._weighted_dist2(px, self.pal)
        fq = pixelart.color_family(self.pal)
        f_lo, f_hi = pixelart.color_family(px, 0.08), pixelart.color_family(px, 0.24)
        d = d + ((f_lo[:, None] != fq[None, :]) & (f_hi[:, None] != fq[None, :])) * 10.0
        idx[solid] = d.argmin(1)
        return idx

    def label(self, idx, radius):
        """Material index per pixel (-1 = empty). Unambiguous colours label themselves;
        ambiguous / outline / unknown colours take the most common candidate material
        around them (window of 2*radius+1)."""
        solid = idx >= 0
        n = len(self.names)
        cand = np.zeros(idx.shape + (n,), bool)
        cand[solid] = self.cand[idx[solid]]
        sure = cand.sum(-1) == 1
        votes = np.stack([ndimage.uniform_filter((sure & cand[..., m]).astype(np.float32), 2 * radius + 1)
                          for m in range(n)], -1)
        free = ~cand.any(-1) | self.every[np.maximum(idx, 0)]          # no candidate, or outline colour
        allowed = np.where(free[..., None], True, cand)
        lab = np.where(allowed, votes, -1).argmax(-1)
        lab[~solid] = -1
        return lab


def tone_levels(lum, lab, names):
    """Per material: sorted luminance cluster centres (k-means in 1D) from the reference."""
    out = {}
    for mi, m in enumerate(names):
        v = lum[lab == mi]
        if v.size < 50:
            continue
        k = TONES.get(m, 3)
        c = np.quantile(v, np.linspace(0.1, 0.9, k))
        for _ in range(30):
            a = np.abs(v[:, None] - c[None]).argmin(1)
            c = np.array([v[a == j].mean() if (a == j).any() else c[j] for j in range(k)])
        out[mi] = np.sort(c)
    return out


LINE_TONE = 9          # lines are their own category, not a shade of the material


def tone_of(lum, lab, levels, lines=None):
    t = np.full(lab.shape, -1)
    for mi, c in levels.items():
        m = lab == mi
        t[m] = np.abs(lum[m][:, None] - c[None]).argmin(1)
    if lines is not None:
        t[lines & (lab >= 0)] = LINE_TONE
    return t


# ----------------------------------------------------------------------------- lines

def line_mask(lum, solid, radius, min_depth=0.08, max_lum=0.42):
    """Thin dark strokes: darker than what's around them (black top-hat). Outside the
    sprite counts as bright, so the silhouette outline is a line too."""
    L = np.where(solid, lum, 1.0)
    fp = np.ones((2 * radius + 1, 2 * radius + 1), bool)
    th = ndimage.grey_closing(L, footprint=fp) - L
    return solid & (th > min_depth) & (L < max_lum)


def skeleton(mask, min_len):
    from skimage.morphology import skeletonize
    sk = skeletonize(mask)
    lab, n = ndimage.label(sk, structure=np.ones((3, 3)))
    if n:
        sizes = ndimage.sum(sk, lab, range(1, n + 1))
        sk &= np.isin(lab, 1 + np.nonzero(sizes >= min_len)[0])
    return sk


# ----------------------------------------------------------------------------- reference

def recipe_for(folder, anim):
    rp = folder / "recipes.json"
    steps = json.loads(rp.read_text(encoding="utf-8"))["steps"] if rp.exists() else []
    for s in steps:
        if s["tool"] in ("import_sprites", "import_native") and s["key"] == anim:
            a = s["args"]
            get = lambda flag, d: float(a[a.index(flag) + 1]) if flag in a else d  # noqa: E731
            if s["tool"] == "import_native":            # native grid shown at exactly 2x
                return {"sheet": ROOT / a[0], "detail": 2, "size": 1}
            return {"sheet": ROOT / a[0], "detail": get("--detail", 1), "size": get("--size", 1)}
    sys.exit(f"no import recipe for '{anim}' in {folder.name}/recipes.json")


def analyse_reference(sheet, mm):
    src = np.asarray(Image.open(sheet).convert("RGBA")).astype(np.float32) / 255
    k, _ = remove_background(src, None, 0.25, despill=False)
    k[..., 3] = clean_specks(k[..., 3])
    poses = []
    for (r0, r1, c0, c1), own in detect_frames(k[..., 3], None):
        crop = k[r0:r1, c0:c1].copy()
        if own is not None:
            crop[..., 3] *= own
        poses.append(crop)
    g = float(np.median([pixelart.detect_pixel_size(c) for c in poses]))
    out = []
    for crop in poses:
        solid = crop[..., 3] > 0.5
        rgb = crop[..., :3]
        idx = mm.palette_index(rgb, solid)
        lab = mm.label(idx, radius=int(round(g)))
        lum = rgb @ LUM
        lines = line_mask(lum, solid, radius=int(round(1.2 * g)))
        sk = skeleton(lines, min_len=int(g))
        out.append({"rgb": rgb, "solid": solid, "idx": idx, "lab": lab, "lum": lum, "lines": lines, "skel": sk})
    fill = [p["solid"] & ~p["lines"] for p in out]          # shades are learned from areas, not lines
    levels = tone_levels(np.concatenate([p["lum"][f] for p, f in zip(out, fill)]),
                         np.concatenate([p["lab"][f] for p, f in zip(out, fill)]), mm.names)
    for p in out:
        p["tone"] = tone_of(p["lum"], p["lab"], levels, p["lines"])
    return out, g, levels


# ----------------------------------------------------------------------------- registration

def register(frame_a, ref, cell):
    """Find where the sprite frame sits on the reference pose: the source position of the
    frame's (0,0) pixel. Scale is fixed (cell = source px per sprite px)."""
    sa = frame_a
    ys, xs = np.nonzero(sa)
    rs = ref["solid"]
    rys, rxs = np.nonzero(rs)
    # first guess: tops and centres of the silhouettes line up
    oy = rys.min() - ys.min() * cell
    ox = rxs.mean() - xs.mean() * cell
    H, W = rs.shape
    yy, xx = np.nonzero(np.ones(sa.shape, bool))

    def iou(oy, ox):
        sy = (oy + (np.arange(sa.shape[0]) + 0.5) * cell).astype(int)
        sx = (ox + (np.arange(sa.shape[1]) + 0.5) * cell).astype(int)
        vy, vx = (sy >= 0) & (sy < H), (sx >= 0) & (sx < W)
        r = np.zeros(sa.shape, bool)
        r[np.ix_(vy, vx)] = rs[np.ix_(sy[vy], sx[vx])]
        return (r & sa).sum() / max(1, (r | sa).sum())
    best = (iou(oy, ox), oy, ox)
    for step in (cell, cell / 4):
        cy, cx = best[1], best[2]
        for dy in np.arange(-4, 4.01) * step:
            for dx in np.arange(-4, 4.01) * step:
                s = iou(cy + dy, cx + dx)
                if s > best[0]:
                    best = (s, cy + dy, cx + dx)
    return best


def sample(ref, oy, ox, cell, shape, key, sub=3):
    """Majority of ref[key] inside each sprite pixel's footprint (sub x sub sample points)."""
    H, W = ref["solid"].shape
    off = (np.arange(sub) + 0.5) / sub
    votes = []
    for fy in off:
        for fx in off:
            sy = (oy + (np.arange(shape[0]) + fy) * cell).astype(int)
            sx = (ox + (np.arange(shape[1]) + fx) * cell).astype(int)
            vy, vx = (sy >= 0) & (sy < H), (sx >= 0) & (sx < W)
            v = np.full(shape, -1)
            v[np.ix_(vy, vx)] = ref[key][np.ix_(sy[vy], sx[vx])]
            votes.append(v)
    votes = np.stack(votes)
    best = np.full(shape, -1)
    cnt = np.zeros(shape, int)
    for val in np.unique(votes):
        if val < 0:
            continue
        c = (votes == val).sum(0)
        upd = c > cnt
        best[upd], cnt[upd] = val, c[upd]
    empty = (votes < 0).sum(0) > votes.shape[0] // 2
    best[empty] = -1
    return best


def ref_lines_on_grid(ref, oy, ox, cell, shape):
    """Reference centre lines rasterised onto the sprite grid."""
    ys, xs = np.nonzero(ref["skel"])
    gy = np.floor((ys - oy) / cell).astype(int)
    gx = np.floor((xs - ox) / cell).astype(int)
    ok = (gy >= 0) & (gy < shape[0]) & (gx >= 0) & (gx < shape[1])
    out = np.zeros(shape, bool)
    out[gy[ok], gx[ok]] = True
    return out


# ----------------------------------------------------------------------------- staircases

def _edge_steps(a):
    """Follow every left and right silhouette edge from row to row; return the lists of
    horizontal steps (dx) along each edge chain."""
    H, W = a.shape
    chains = []
    for side in (0, 1):
        m = a if side == 0 else a[:, ::-1]
        prev = np.zeros_like(m)
        prev[:, 1:] = m[:, :-1]
        edges = [list(np.nonzero(m[y] & ~prev[y])[0]) for y in range(H)]
        open_ = {}                                      # x of edge in previous row -> chain
        for y in range(H):
            new = {}
            for x in edges[y]:
                best = None
                for px in open_:
                    if abs(px - x) <= 4 and (best is None or abs(px - x) < abs(best - x)):
                        best = px
                if best is not None:
                    ch = open_.pop(best)
                    ch.append(x - best)
                else:
                    ch = []
                    chains.append(ch)
                new[x] = ch
            open_ = new
    return chains


def staircase(a):
    """(irregular steps, all steps) along the silhouette, scanning rows and columns. A step is
    irregular when it differs from the one before by more than 1 px (2,2,2 or 1,2,1,2 are clean
    pixel-art lines; 1,3 or 0,2 are uneven blocks)."""
    bad = tot = 0
    for m in (a, a.T):
        for ch in _edge_steps(m):
            ch = [d for d in ch if abs(d) <= 4]
            for d0, d1 in zip(ch, ch[1:]):
                if d0 == 0 and d1 == 0:
                    continue                                # a straight vertical run: not a diagonal
                tot += 1
                bad += abs(d1 - d0) > 1
    return bad, tot


# ----------------------------------------------------------------------------- scoring

def score_frame(frame, ref, mm, levels, cell):
    a = frame[..., 3] > 0
    s, oy, ox = register(a, ref, cell)
    rgb = frame[..., :3].astype(np.float32) / 255
    idx = mm.palette_index(rgb, a)
    lab = mm.label(idx, radius=2)
    lum = rgb @ LUM
    s_lines = line_mask(lum, a, radius=2)
    tone = tone_of(lum, lab, levels, s_lines)
    r_lab = sample(ref, oy, ox, cell, a.shape, "lab")
    r_tone = sample(ref, oy, ox, cell, a.shape, "tone")
    both = a & (r_lab >= 0)
    mat_ok = both & (lab == r_lab)
    # tone is judged on areas: where neither side has a line (lines are scored separately)
    area = mat_ok & (tone != LINE_TONE) & (r_tone != LINE_TONE)
    tone_ok = area & (tone == r_tone)
    r_lines = ref_lines_on_grid(ref, oy, ox, cell, a.shape)
    near = lambda m: ndimage.binary_dilation(m, structure=np.ones((3, 3)))  # noqa: E731
    recall_hit = r_lines & near(s_lines)
    prec_hit = s_lines & near(r_lines)
    from skimage.morphology import skeletonize
    s_skel = skeletonize(s_lines)
    # doubled corners: the corner pixel of an L in a 1-px line (exactly two line neighbours, one
    # vertical and one horizontal) - what pixel-perfect drawing removes. Thick lines don't count.
    nb = lambda m, dy, dx: np.pad(m, 1)[1 + dy:1 + dy + m.shape[0], 1 + dx:1 + dx + m.shape[1]]  # noqa: E731
    n8 = sum(nb(s_lines, dy, dx).astype(int) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
    corners = int((s_lines & (n8 == 2) & (nb(s_lines, -1, 0) | nb(s_lines, 1, 0))
                   & (nb(s_lines, 0, -1) | nb(s_lines, 0, 1))).sum())
    # single-pixel tone islands
    key = np.where(a, lab * 10 + np.maximum(tone, 0), -1)
    specks = 0
    for v in np.unique(key[a]):
        cc, n = ndimage.label(key == v, structure=np.ones((3, 3)))
        if n:
            specks += int((ndimage.sum(np.ones_like(cc), cc, range(1, n + 1)) == 1).sum())
    import color_rules
    rules = color_rules.load(mm_folder)
    stray = int(color_rules.Materials(rules).offcolor(frame)[0].sum()) if rules else 0
    diag = {"mat_bad": both & ~mat_ok, "tone_bad": area & ~tone_ok,
            "missed": r_lines & ~recall_hit, "extra": s_lines & ~prec_hit}
    speck_mask = np.zeros(a.shape, bool)
    for v in np.unique(key[a]):
        cc, n = ndimage.label(key == v, structure=np.ones((3, 3)))
        if n:
            sizes = ndimage.sum(np.ones_like(cc), cc, range(1, n + 1))
            speck_mask |= np.isin(cc, 1 + np.nonzero(sizes == 1)[0])
    diag["speck"] = speck_mask
    n_px = int(a.sum())
    st_bad, st_tot = staircase(a)
    return {
        "steps": 100 * st_bad / max(1, st_tot),
        "silhouette": float(s), "material": mat_ok.sum() / max(1, both.sum()),
        "tone": tone_ok.sum() / max(1, area.sum()),
        "line_recall": recall_hit.sum() / max(1, r_lines.sum()),
        "line_precision": prec_hit.sum() / max(1, s_lines.sum()),
        "line_width": s_lines.sum() / max(1, s_skel.sum()),
        "corners": 100 * corners / max(1, s_lines.sum()),
        "stray": 1000 * stray / max(1, n_px), "specks": 1000 * specks / max(1, n_px),
    }, diag


mm_folder = None


def score_version(frames, refs, mm, levels, cell):
    per = []
    diags = []
    for f, ref in zip(frames, refs):
        sc, dg = score_frame(f, ref, mm, levels, cell)
        per.append(sc)
        diags.append(dg)
    out = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    fl = []
    for i in range(len(frames)):
        ch = pixelart.frame_changes(frames[i - 1].astype(np.float32) / 255, frames[i].astype(np.float32) / 255)
        fl.append(int((ch[0] if isinstance(ch, tuple) else ch).sum()))
    out["flicker"] = float(np.mean(fl))
    return out, per, diags


ROWS = [("steps", "uneven outline steps %", "{:.1f}", -1), ("silhouette", "silhouette match", "{:.1%}", +1), ("material", "material match", "{:.1%}", +1),
        ("tone", "tone match", "{:.1%}", +1), ("line_recall", "line recall", "{:.1%}", +1),
        ("line_precision", "line precision", "{:.1%}", +1), ("line_width", "line width (1.00 = 1 px)", "{:.2f}", -1),
        ("corners", "doubled corners /100 line px", "{:.1f}", -1), ("stray", "stray colours /1000 px", "{:.1f}", -1),
        ("specks", "tone specks /1000 px", "{:.1f}", -1), ("flicker", "flicker px per frame", "{:.0f}", -1)]


def load_version(spec, anim):
    """'fighter' or 'fighter:relative/file.png' -> (label, frames uint8 list)."""
    fid, _, file = spec.partition(":")
    folder = find_fighter(fid)
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    a = raw["animations"][anim]
    fw = raw["frame_size"][0]
    p = folder / (file or a["file"])
    if file and not p.exists() and (ROOT / file).exists():
        p = ROOT / file                       # e.g. a snapshot: backups/snapshots/.../idle.png
    s = np.asarray(Image.open(p).convert("RGBA"))
    return spec, [s[:, i * fw:(i + 1) * fw] for i in range(a["frames"])]


def main():
    global mm_folder
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("animation")
    ap.add_argument("--also", nargs="*", default=[], help="other versions: fighter or fighter:file.png")
    ap.add_argument("--names", nargs="*", help="short labels for the versions, in order (first = the fighter)")
    args = ap.parse_args()
    folder = find_fighter(args.fighter)
    mm_folder = folder
    rec = recipe_for(folder, args.animation)
    mm = MaterialModel(folder)
    print(f"reference: {rec['sheet'].name}  (detail {rec['detail']:g}, size {rec['size']:g})")
    refs, g, levels = analyse_reference(rec["sheet"], mm)
    cell = g / rec["detail"] / rec["size"]
    print(f"Codex pixel {g:.2f} source px; one sprite px = {cell:.2f} source px; {len(refs)} poses")
    for mi, c in levels.items():
        print(f"  tones {mm.names[mi]:7s} " + "  ".join(f"{v:.2f}" for v in c))

    specs = [args.fighter] + args.also
    per_cell = [g / float(v.split("@")[1]) if "@" in v else cell for v in specs]
    versions = [load_version(v.split("@")[0], args.animation) for v in specs]
    # an exact integer scale ("@2") is scored at its native size: one pixel per Codex pixel, so
    # specks, steps and stray colours aren't hidden inside 2x2 blocks
    for j, v in enumerate(specs):
        if "@" in v and float(v.split("@")[1]).is_integer() and int(float(v.split("@")[1])) > 1:
            n = int(float(v.split("@")[1]))
            versions[j] = (versions[j][0] + " (native)", [f[::n, ::n] for f in versions[j][1]])
            per_cell[j] = g
    if args.names:
        versions = [(nm, fr) for nm, (_, fr) in zip(args.names + [l for l, _ in versions][len(args.names):], versions)]
    results = []
    for (label, frames), vcell in zip(versions, per_cell):
        if len(frames) != len(refs):
            print(f"!! {label}: {len(frames)} frames but {len(refs)} reference poses - scoring the first "
                  f"{min(len(frames), len(refs))} in order")
        n = min(len(frames), len(refs))
        tot, per, diags = score_version(frames[:n], refs[:n], mm, levels, vcell)
        results.append((label, frames[:n], tot, per, diags))

    # print scorecard
    w = max(len(l) for l, *_ in results)
    print("\n" + " " * 30 + "  ".join(f"{l:>{max(w, 10)}}" for l, *_ in results))
    for key, name, fmt, _ in ROWS:
        print(f"  {name:28s}" + "  ".join(f"{fmt.format(r[2][key]):>{max(w, 10)}}" for r in results))

    guides = GUIDES / args.fighter
    guides.mkdir(parents=True, exist_ok=True)
    (guides / f"score_{args.animation}.json").write_text(json.dumps(
        {l: {"total": t, "frames": p} for l, _, t, p, _ in results}, indent=1), encoding="utf-8")
    draw_reference(refs, mm, guides / f"reference_{args.animation}.png")
    draw_scorecard(results, guides / f"score_{args.animation}.png", args.animation)
    print("\nscorecard: ", guides / f"score_{args.animation}.png")
    print("reference: ", guides / f"reference_{args.animation}.png")


def draw_reference(refs, mm, path, z=1):
    rows = []
    for p in refs[:3]:
        H, W = p["solid"].shape
        bg = np.array([60, 56, 74]) / 255
        rgb = np.where(p["solid"][..., None], p["rgb"], bg)
        mat = np.zeros((H, W, 3))
        for mi, m in enumerate(mm.names):
            mat[p["lab"] == mi] = np.array(MAT_COLORS.get(m, (255, 0, 255))) / 255
        mat[~p["solid"]] = bg
        tone = np.zeros((H, W, 3)) + bg
        t = p["tone"]
        for mi in range(len(mm.names)):
            m = (p["lab"] == mi) & (t >= 0)
            k = TONES.get(mm.names[mi], 3)
            shade = np.where(t[m] == LINE_TONE, 0.08, 0.25 + 0.75 * np.minimum(t[m], k - 1) / max(1, k - 1))[:, None]
            tone[m] = shade * np.array(MAT_COLORS.get(mm.names[mi], (255, 0, 255))) / 255
        lines = rgb * 0.35
        lines[p["lines"]] = (0.4, 0.4, 0.9)
        lines[p["skel"]] = (1, 1, 0.3)
        rows.append(np.concatenate([rgb, mat, tone, lines], 1))
    img = (np.concatenate(rows, 0) * 255).astype(np.uint8)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    f = font(16)
    W = refs[0]["solid"].shape[1]
    for i, t in enumerate(["reference", "materials", "tones (dark -> light)", "lines (yellow = centre line)"]):
        d.text((i * W + 6, 6), t, fill=(255, 255, 255), font=f)
    im.save(path)


def draw_scorecard(results, path, anim, z=3):
    f_big, f, f_s = font(20), font(16), font(13)
    fh, fw = results[0][1][0].shape[:2]
    allm = np.any([fr[..., 3] > 0 for _, frames, *_ in results for fr in frames], axis=0)
    ys, xs = np.nonzero(allm)
    y0, y1, x0, x1 = max(0, ys.min() - 2), ys.max() + 3, max(0, xs.min() - 2), xs.max() + 3
    ch, cw = (y1 - y0) * z, (x1 - x0) * z
    n = len(results[0][1])
    table_w = 330 + 150 * len(results)
    W = max(table_w, 200 + n * (cw + 8))
    H = 60 + 26 * (len(ROWS) + 1) + 20 + len(results) * (ch + 40)
    im = Image.new("RGB", (W, H), (28, 26, 36))
    d = ImageDraw.Draw(im)
    d.text((12, 10), f"{anim}: how well each version captures the reference", fill=(255, 230, 120), font=f_big)
    y = 50
    for j, (label, *_rest) in enumerate(results):
        d.text((330 + 150 * j, y), label, fill=(230, 230, 240), font=f)
    for key, name, fmt, better in ROWS:
        y += 26
        d.text((12, y), name, fill=(200, 200, 215), font=f)
        vals = [r[2][key] for r in results]
        best = max(vals) if better > 0 else min(vals)
        for j, v in enumerate(vals):
            col = (120, 230, 120) if (len(vals) > 1 and abs(v - best) < 1e-9) else (230, 230, 240)
            d.text((330 + 150 * j, y), fmt.format(v), fill=col, font=f)
    y += 40
    cols = {"mat_bad": (255, 60, 60), "tone_bad": (255, 160, 40), "missed": (40, 220, 255),
            "extra": (255, 0, 255), "speck": (255, 240, 60)}
    for label, frames, tot, per, diags in results:
        d.text((12, y + ch // 2), label, fill=(255, 230, 120), font=f)
        for i, (fr, dg) in enumerate(zip(frames, diags)):
            al = fr[..., 3:4] / 255.
            base = (fr[..., :3] * al + np.array([60, 56, 74]) * (1 - al)) * 0.4
            for k, c in cols.items():
                base[dg[k]] = c
            tile = Image.fromarray(base[y0:y1, x0:x1].astype(np.uint8)).resize((cw, ch), Image.NEAREST)
            im.paste(tile, (200 + i * (cw + 8), y))
        y += ch + 40
    d.text((12, H - 22), "red = wrong material   orange = wrong tone   cyan = missed reference line   "
                         "magenta = extra line   yellow = tone speck", fill=(170, 170, 190), font=f_s)
    im.save(path)


if __name__ == "__main__":
    main()
