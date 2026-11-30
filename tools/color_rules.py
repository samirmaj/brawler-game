"""Systematic clean-up of off-colour pixels: materials + replacement rules.

Every material (hoodie, jeans, skin, ...) has its own few shades. An off-colour pixel is
one whose colour doesn't belong to the material around it (a light blue pixel inside the
grey hoodie). Instead of painting those away by hand in every frame, you write a rule
once and it's applied to every sprite, now and on every future import.

    python tools/color_rules.py ally_v2 init      # guess the materials, write color_rules.json + chart
    python tools/color_rules.py ally_v2 report    # find every off-colour case, grouped, with pictures
    python tools/rebuild_art.py ally_v2           # rebuild: the importer applies the rules

Files:
  content/characters/<f>/color_rules.json
      "materials": {"hoodie": ["#b4b0aa", ...], ...}   which palette colours each material may use
      "everywhere": ["#07070a", ...]   colours allowed in every material (outline, seams, eye lines)
      "rules": [ {"in": "hoodie", "from": "#8a9ab0", "to": "nearest"}, ... ]
          in    the material around the pixel
          from  the off colour, or "*" for any colour that isn't the material's
          to    a colour ("#b4b0aa"), "nearest" (the closest shade of the material), or "keep"
  art_guides/<f>/materials.png       the palette sorted into materials, with numbers and hex
  art_guides/<f>/offcolor_report.png  every case: the pixel colour, where it sits, how often,
                                      zoomed examples with the pixel circled

The report also writes every case it found into color_rules.json under "found", with
"to": null. Change null to a colour, "nearest" or "keep", run report again (it moves
the decided ones into "rules"), then rebuild.
"""
import argparse
import colorsys
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import jsonfmt  # noqa: E402
from engine.settings import GUIDES  # noqa: E402

FILE = "color_rules.json"
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
SKIP = ("expr_codex", "walk8")      # reference sheets, not game sprites

# guesses: (hue range or None, sat range, value range, where on the body: row fraction from the top)
GUESS = [
    ("outline", None, (0.0, 1.0), (0.0, 0.10), (0.0, 1.0)),
    ("skin",    (5, 40), (0.18, 0.65), (0.50, 1.00), (0.0, 0.75)),
    ("hair",    (0, 40), (0.30, 0.95), (0.15, 0.55), (0.0, 0.40)),
    ("shoes",   (-25, 12), (0.35, 1.00), (0.15, 0.75), (0.80, 1.0)),
    ("soles",   None, (0.00, 0.30), (0.65, 1.00), (0.85, 1.0)),
    ("jeans",   (190, 240), (0.15, 1.00), (0.20, 1.00), (0.40, 1.0)),
    ("hoodie",  None, (0.00, 0.18), (0.40, 1.00), (0.0, 0.62)),
    ("jacket",  None, (0.00, 1.00), (0.00, 0.40), (0.15, 0.75)),
]


def hx(c):
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


def unhex(s):
    return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))


def key_of(rgb):
    rgb = rgb.astype(np.int64)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def kint(s):
    r, g, b = unhex(s)
    return (r << 16) | (g << 8) | b


def find(fighter):
    from import_sprites import find_fighter
    return find_fighter(fighter)


def load(folder):
    p = folder / FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def sheets(folder):
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    fw = raw["frame_size"][0]
    for name, a in raw["animations"].items():
        p = folder / a["file"]
        if name in SKIP or "@" in name or not p.exists():
            continue
        s = np.asarray(Image.open(p).convert("RGBA"))
        yield name, [s[:, i * fw:(i + 1) * fw] for i in range(a["frames"])]


# ----------------------------------------------------------------------------- core

class Materials:
    def __init__(self, data):
        self.names = list(data["materials"])
        self.every = {kint(c) for c in data.get("everywhere", [])}
        self.cols = {m: {kint(c) for c in cs} for m, cs in data["materials"].items()}
        self.rgb = {m: np.array([unhex(c) for c in cs], np.float32) for m, cs in data["materials"].items()}
        self.of = defaultdict(set)               # colour -> materials it belongs to
        for m, cs in self.cols.items():
            for c in cs:
                self.of[c].add(m)

    def context(self, key):
        """(H, W) colour keys (-1 = empty) -> (H, W) index of the material most neighbours
        belong to (-1 if no clear majority: fewer than 6 of 8 neighbours)."""
        H, W = key.shape
        pk = np.pad(key, 1, constant_values=-1)
        votes = np.zeros((len(self.names), H, W), np.int16)
        for dy, dx in N8:
            nb = pk[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
            for mi, m in enumerate(self.names):
                votes[mi] += np.isin(nb, list(self.cols[m]))
        best = votes.argmax(0)
        ok = votes.max(0) >= 6
        return np.where(ok, best, -1)

    def offcolor(self, frame):
        """Pixels whose colour isn't in the material around them. Returns (mask, ctx, key)."""
        a = frame[..., 3] > 0
        key = np.where(a, key_of(frame[..., :3]), -1)
        ctx = self.context(key)
        # pixels on the silhouette edge are outline work, not material: leave them out
        inner = a.copy()
        for dy, dx in N8:
            inner &= np.pad(a, 1)[1 + dy:1 + dy + a.shape[0], 1 + dx:1 + dx + a.shape[1]]
        ctx = np.where(inner, ctx, -1)
        off = np.zeros(a.shape, bool)
        for mi, m in enumerate(self.names):
            sel = a & (ctx == mi)
            if sel.any():
                allowed = list(self.cols[m] | self.every)
                off |= sel & ~np.isin(key, allowed)
        return off, ctx, key


def apply_rules(frame, data):
    """Apply color_rules to one RGBA frame (uint8 or float 0..1), in place. Returns px changed."""
    if not data or not data.get("rules"):
        return 0
    is_float = frame.dtype != np.uint8
    f8 = (np.clip(frame, 0, 1) * 255 + 0.5).astype(np.uint8) if is_float else frame
    mats = Materials(data)
    off, ctx, key = mats.offcolor(f8)
    out = f8.copy()
    changed = 0
    for r in data["rules"]:
        to = r.get("to")
        if to in (None, "keep") or r["in"] not in mats.names:
            continue
        mi = mats.names.index(r["in"])
        sel = off & (ctx == mi)
        if r.get("from", "*") != "*":
            sel &= key == kint(r["from"])
        if not sel.any():
            continue
        if to == "nearest":
            ramp = mats.rgb[r["in"]]
            px = f8[sel][:, :3].astype(np.float32)
            d = (((px[:, None] - ramp[None]) ** 2) * np.array([2.0, 4.0, 3.0])).sum(-1)
            out[sel, :3] = ramp[d.argmin(1)].astype(np.uint8)
        else:
            out[sel, :3] = unhex(to)
        off &= ~sel
        changed += int(sel.sum())
    if is_float:
        frame[..., :3] = out[..., :3].astype(np.float32) / 255
    else:
        frame[...] = out
    return changed


# ----------------------------------------------------------------------------- init

def guess_materials(folder):
    import pixelart
    pal = pixelart.load_palette(folder)
    pal8 = (pal * 255 + 0.5).astype(int) if pal.max() <= 1 else pal.astype(int)
    rows = defaultdict(list)
    count = Counter()
    for name, frames in sheets(folder):
        for f in frames:
            a = f[..., 3] > 0
            if not a.any():
                continue
            ys = np.nonzero(a.any(1))[0]
            top, h = ys[0], ys[-1] - ys[0] + 1
            k = key_of(f[..., :3])
            for y, x in zip(*np.nonzero(a)):
                pass
            yy = np.indices(a.shape)[0]
            for c in np.unique(k[a]):
                m = a & (k == c)
                rows[int(c)].append(float(np.median((yy[m] - top) / h)))
                count[int(c)] += int(m.sum())
    mats = defaultdict(list)
    unassigned = []
    for c in pal8:
        kc = (c[0] << 16) | (c[1] << 8) | c[2]
        r, g, b = c / 255
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        h = h * 360
        h = h - 360 if h > 180 else h
        row = float(np.median(rows[kc])) if rows[kc] else 0.5
        for name, hr, sr, vr, yr in GUESS:
            hh = h + 360 if (hr and hr[0] >= 0 and h < -60) else h
            if hr and not (hr[0] <= hh <= hr[1]):
                continue
            if sr[0] <= s <= sr[1] and vr[0] <= v <= vr[1] and yr[0] <= row <= yr[1]:
                mats[name].append(hx(c))
                break
        else:
            unassigned.append(hx(c))
    every = mats.pop("outline", [])
    order = ["hoodie", "hair", "skin", "jacket", "jeans", "shoes", "soles"]
    data = {
        "_comment": "Materials and off-colour rules. See tools/color_rules.py. A colour may be listed "
                    "in several materials. 'everywhere' = allowed inside any material (outline, seams).",
        "everywhere": every,
        "materials": {m: mats.get(m, []) for m in order},
        "unassigned": unassigned,
        "rules": [],
        "found": [],
    }
    return data, count


def chart(folder, data, count, path):
    f_lab, f_s = font(18), font(13)
    rows = [("everywhere", data["everywhere"])] + list(data["materials"].items()) + \
        [("unassigned", data.get("unassigned", []))]
    sw = 64
    W = 170 + max(len(c) for _, c in rows) * (sw + 10) + 10
    H = 20 + len(rows) * (sw + 44)
    im = Image.new("RGB", (max(W, 600), H), (28, 26, 36))
    d = ImageDraw.Draw(im)
    y = 14
    for name, cols in rows:
        d.text((10, y + sw // 2 - 10), name, fill=(255, 230, 120), font=f_lab)
        for i, c in enumerate(cols):
            x = 170 + i * (sw + 10)
            d.rectangle([x, y, x + sw, y + sw], fill=unhex(c), outline=(90, 90, 100))
            d.text((x, y + sw + 3), c, fill=(220, 220, 230), font=f_s)
            d.text((x, y + sw + 18), f"{count.get(kint(c), 0)} px", fill=(150, 150, 170), font=f_s)
        y += sw + 44
    im.save(path)


def font(size):
    for f in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


# ----------------------------------------------------------------------------- report

def is_line(c):
    """Dark colours (max channel < 56) are lines: outlines, seams, borders between materials."""
    return max((c >> 16) & 255, (c >> 8) & 255, c & 255) < 56


def report(folder, data, fighter, lines=False):
    mats = Materials(data)
    cases = defaultdict(list)          # (material, colour) -> [(anim, frame, y, x, crop)]
    for name, frames in sheets(folder):
        for i, f in enumerate(frames):
            off, ctx, key = mats.offcolor(f)
            for y, x in zip(*np.nonzero(off)):
                if is_line(int(key[y, x])) != lines:
                    continue
                cases[(mats.names[ctx[y, x]], int(key[y, x]))].append((name, i + 1, y, x, f))
    # sync the "found" list: keep decisions, move decided ones into rules
    decided = {(r["in"], r.get("from", "*")): r for r in data.get("rules", [])}
    for fd in data.get("found", []):
        if fd.get("to") is not None and (fd["in"], fd["from"]) not in decided:
            r = {"in": fd["in"], "from": fd["from"], "to": fd["to"]}
            data["rules"].append(r)
            decided[(r["in"], r["from"])] = r
    found = []
    order = sorted(cases.items(), key=lambda kv: -len(kv[1]))
    for (m, c), lst in order:
        hc = "#%06x" % c
        if (m, hc) in decided or (m, "*") in decided:
            continue
        anims = Counter(a for a, *_ in lst)
        found.append({"in": m, "from": hc, "count": len(lst),
                      "where": ", ".join(f"{a} {n}" for a, n in anims.most_common()), "to": None})
    if lines:
        found += [f for f in data.get("found", []) if not is_line(kint(f["from"]))]
    else:
        found += [f for f in data.get("found", []) if is_line(kint(f["from"])) and f.get("to") is None]
    data["found"] = found
    jsonfmt.save(folder / FILE, data)

    # picture: one row per open case: swatches, count, 4 zoomed examples with the pixel circled
    open_keys = {(f["in"], f["from"]) for f in found}
    open_cases = [(k, v) for k, v in order if (k[0], "#%06x" % k[1]) in open_keys]
    Z, R = 6, 9
    cell = (2 * R + 1) * Z
    f_lab, f_s = font(15), font(12)
    H = 20 + len(open_cases) * (cell + 16)
    im = Image.new("RGB", (330 + 4 * (cell + 8), max(H, 60)), (28, 26, 36))
    d = ImageDraw.Draw(im)
    y = 10
    for n, ((m, c), lst) in enumerate(open_cases, 1):
        hc = "#%06x" % c
        d.text((8, y + 4), f"{n}.", fill=(255, 230, 120), font=f_lab)
        d.rectangle([40, y, 80, y + 40], fill=unhex(hc), outline=(200, 200, 200))
        d.text((88, y + 2), f"{hc}  in {m}", fill=(235, 235, 245), font=f_lab)
        d.text((88, y + 22), f"{len(lst)} px", fill=(160, 160, 180), font=f_s)
        ramp = data["materials"][m]
        for j, rc in enumerate(ramp[:10]):
            d.rectangle([88 + j * 22, y + 40, 106 + j * 22, y + 58], fill=unhex(rc), outline=(80, 80, 90))
        d.text((88, y + 60), f"{m} shades", fill=(130, 130, 150), font=f_s)
        step = max(1, len(lst) // 4)
        for j, (a, fi, py, px, f) in enumerate(lst[::step][:4]):
            pad = np.zeros((f.shape[0] + 2 * R, f.shape[1] + 2 * R, 4), np.uint8)
            pad[R:-R, R:-R] = f
            crop = pad[py:py + 2 * R + 1, px:px + 2 * R + 1]
            bg = np.full(crop.shape[:2] + (3,), (60, 56, 74), np.uint8)
            al = crop[..., 3:4] / 255.
            img = Image.fromarray((crop[..., :3] * al + bg * (1 - al)).astype(np.uint8)) \
                .resize((cell, cell), Image.NEAREST)
            x0 = 330 + j * (cell + 8)
            im.paste(img, (x0, y))
            dd = ImageDraw.Draw(im)
            dd.ellipse([x0 + R * Z - 5, y + R * Z - 5, x0 + (R + 1) * Z + 5, y + (R + 1) * Z + 5],
                       outline=(255, 0, 255), width=2)
            dd.text((x0 + 2, y + cell - 14), f"{a}:{fi}", fill=(255, 255, 255), font=f_s)
        y += cell + 16
    path = GUIDES / fighter / ("offcolor_lines.png" if lines else "offcolor_report.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    total = sum(len(v) for v in cases.values())
    shown = [f for f in found if is_line(kint(f["from"])) == lines]
    print(f"{'dark line' if lines else 'off-colour'} px: {total} in {len(cases)} cases; {len(shown)} open "
          f"(to: null), {len(data['rules'])} rule(s)")
    for i, fd in enumerate(shown[:40], 1):
        print(f"  {i:2d}. {fd['from']} in {fd['in']:7s} {fd['count']:4d} px   ({fd['where']})")
    print("picture:", path)
    print("rules:  ", folder / FILE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("command", choices=["init", "report"])
    ap.add_argument("--force", action="store_true", help="init: overwrite an existing color_rules.json")
    ap.add_argument("--lines", action="store_true",
                    help="report: only the dark line colours (outlines, seams) found inside other materials; "
                         "left out by default since most are wanted")
    args = ap.parse_args()
    folder = find(args.fighter)
    if args.command == "init":
        if (folder / FILE).exists() and not args.force:
            sys.exit(f"{folder / FILE} exists (use --force to start over)")
        data, count = guess_materials(folder)
        jsonfmt.save(folder / FILE, data)
        p = GUIDES / args.fighter / "materials.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        chart(folder, data, count, p)
        for m, cs in data["materials"].items():
            print(f"  {m:8s} {len(cs)} colours")
        print(f"  everywhere {len(data['everywhere'])}, unassigned {len(data['unassigned'])}")
        print("chart:", p)
    else:
        data = load(folder)
        if data is None:
            sys.exit("no color_rules.json yet - run init first")
        report(folder, data, args.fighter, args.lines)


if __name__ == "__main__":
    main()
