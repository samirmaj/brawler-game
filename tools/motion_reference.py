"""Reference sheet + GIF of an animation, to study its motion (or show it to Codex).

    python tools/motion_reference.py ally_v2 idle
    python tools/motion_reference.py ally_v2 idle --source raw/ally-art/roxy-combat-idle-green.png

Writes to art_guides/<fighter>/:
  <anim>_reference.png   every frame zoomed (number, ms, ground line), an overlay of all
                         frames' outlines in different colours, and a table of how far the
                         head, front fist and rear fist move per frame (in game pixels)
  <anim>_reference.gif   the animation at its real timing, zoomed
  <anim>_source.gif      with --source: the original frames from the raw sheet, same timing
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.settings import GUIDES  # noqa: E402
from import_sprites import find_fighter  # noqa: E402

COLS = [(255, 80, 80), (255, 200, 60), (90, 230, 90), (60, 200, 255), (170, 110, 255), (255, 110, 220),
        (255, 255, 255), (255, 150, 60)]
BG = (44, 40, 58)


def font(size):
    for f in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def keypoints(f, ax, ay):
    """Rough landmarks in game px relative to the feet anchor: head centre (top of the
    sprite), front fist (front-most pixel above the waist), rear fist (rear-most above the waist)."""
    a = f[..., 3] > 0
    ys, xs = np.nonzero(a)
    top, bot = ys.min(), ys.max()
    h = bot - top
    head = a[top:top + max(1, h // 6)]
    hy, hx = np.nonzero(head)
    upper = a[top + h // 5: top + int(h * 0.5)]
    uy, ux = np.nonzero(upper)
    fx = ux.max()
    fy = uy[ux == fx].mean() + top + h // 5
    rx = ux.min()
    ry = uy[ux == rx].mean() + top + h // 5
    return {"head": (hx.mean() - ax, top - ay), "front fist": (fx - ax, fy - ay), "rear fist": (rx - ax, ry - ay)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("animation")
    ap.add_argument("--source", help="the raw sheet the frames came from (adds <anim>_source.gif)")
    ap.add_argument("--zoom", type=int, default=4)
    args = ap.parse_args()
    folder = find_fighter(args.fighter)
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    a = raw["animations"][args.animation]
    fw, fh = raw["frame_size"]
    ax, ay = raw["anchor"]
    sheet = np.asarray(Image.open(folder / a["file"]).convert("RGBA"))
    n = a["frames"]
    frames = [sheet[:, i * fw:(i + 1) * fw] for i in range(n)]
    dur = a.get("durations") or [round(1000 / a.get("fps", 12))] * n
    z = args.zoom

    # common crop around everything that's drawn
    allm = np.any([f[..., 3] > 0 for f in frames], axis=0)
    ys, xs = np.nonzero(allm)
    y0, y1 = max(0, ys.min() - 4), min(fh, max(ys.max(), ay) + 3)
    x0, x1 = max(0, xs.min() - 6), min(fw, xs.max() + 7)
    cw, ch = (x1 - x0) * z, (y1 - y0) * z
    f_big, f_small = font(22), font(16)

    def render(f):
        im = Image.new("RGBA", (fw, fh), BG + (255,))
        im.alpha_composite(Image.fromarray(np.ascontiguousarray(f), "RGBA"))
        return im.crop((x0, y0, x1, y1)).resize((cw, ch), Image.NEAREST)

    # overlay: every frame's outline in its own colour
    ov = Image.new("RGB", (x1 - x0, y1 - y0), BG)
    op = np.asarray(ov).copy()
    from scipy import ndimage
    for i, f in enumerate(frames):
        m = f[y0:y1, x0:x1, 3] > 0
        edge = m & ~ndimage.binary_erosion(m)
        op[edge] = COLS[i % len(COLS)]
    ov = Image.fromarray(op).resize((cw, ch), Image.NEAREST)

    kp = [keypoints(f, ax, ay) for f in frames]
    table_h = 40 + 28 * (len(kp[0]) + 1)
    W = (cw + 12) * (n + 1) + 12
    H = ch + 60 + table_h
    out = Image.new("RGB", (W, H), (28, 26, 36))
    d = ImageDraw.Draw(out)
    for i, f in enumerate(frames):
        x = 12 + i * (cw + 12)
        out.paste(render(f), (x, 40))
        gy = 40 + (ay - y0) * z
        d.line([(x, gy), (x + cw, gy)], fill=(60, 140, 60), width=2)
        d.rectangle([x, 40, x + cw - 1, 40 + ch - 1], outline=COLS[i % len(COLS)], width=3)
        d.text((x + 4, 8), f"{i + 1}   {dur[i]} ms", fill=COLS[i % len(COLS)], font=f_big)
    x = 12 + n * (cw + 12)
    out.paste(ov, (x, 40))
    d.text((x + 4, 8), "all frames", fill=(230, 230, 230), font=f_big)

    # motion table: position per frame relative to frame 1 (game px), and the total range
    ty = 60 + ch
    d.text((12, ty), f"movement per frame relative to frame 1 (game pixels, x right / y down)   "
                     f"1 game px = {z} px here", fill=(200, 200, 220), font=f_small)
    for r, name in enumerate(kp[0]):
        yy = ty + 30 + r * 28
        d.text((12, yy), name, fill=(230, 230, 230), font=f_small)
        xs_ = [p[name][0] for p in kp]
        ys_ = [p[name][1] for p in kp]
        for i, p in enumerate(kp):
            dx, dy = p[name][0] - kp[0][name][0], p[name][1] - kp[0][name][1]
            d.text((140 + i * 120, yy), f"{dx:+.0f}, {dy:+.0f}", fill=COLS[i % len(COLS)], font=f_small)
        d.text((140 + n * 120, yy), f"range {max(xs_) - min(xs_):.0f} x {max(ys_) - min(ys_):.0f} px",
               fill=(200, 200, 220), font=f_small)
    guides = GUIDES / args.fighter
    guides.mkdir(parents=True, exist_ok=True)
    png = guides / f"{args.animation}_reference.png"
    out.save(png)

    gif = [render(f).convert("RGB").convert("P", palette=Image.ADAPTIVE) for f in frames]
    gif[0].save(guides / f"{args.animation}_reference.gif", save_all=True, append_images=gif[1:],
                duration=dur, loop=0)
    print("sheet:", png)
    print("gif:  ", guides / f"{args.animation}_reference.gif")

    if args.source:
        from import_sprites import clean_specks, detect_frames, remove_background
        src = np.asarray(Image.open(args.source).convert("RGBA")).astype(np.float32) / 255
        k, _ = remove_background(src, None, 0.25)
        k[..., 3] = clean_specks(k[..., 3])
        found = detect_frames(k[..., 3], None)
        # the sheet is a grid of equal cells: cut the SAME window out of every cell, so the
        # GIF shows exactly the motion that was drawn (no re-centring per pose)
        boxes = [b for b, _ in found]
        def clusters(v):
            v = sorted(v)
            groups = [[v[0]]]
            for x in v[1:]:
                (groups[-1].append(x) if x - groups[-1][-1] < 100 else groups.append([x]))
            return len(groups)
        Hs, Ws = k.shape[:2]
        cols, rows = clusters([b[2] for b in boxes]), clusters([b[0] for b in boxes])
        cw_, ch_ = Ws / cols, Hs / rows
        rel = [(b[0] - int(b[0] // ch_) * ch_, b[1] - int(b[0] // ch_) * ch_,
                b[2] - int(b[2] // cw_) * cw_, b[3] - int(b[2] // cw_) * cw_) for b in boxes]
        ry0, ry1 = int(min(r[0] for r in rel)) - 10, int(max(r[1] for r in rel)) + 10
        rx0, rx1 = int(min(r[2] for r in rel)) - 20, int(max(r[3] for r in rel)) + 20
        imgs = []
        for b in boxes:
            oy, ox = int(b[0] // ch_) * ch_, int(b[2] // cw_) * cw_
            y0_, x0_ = int(oy + ry0), int(ox + rx0)
            crop = Image.fromarray((np.clip(k[max(0, y0_):int(oy + ry1), max(0, x0_):int(ox + rx1)], 0, 1) * 255)
                                   .astype(np.uint8), "RGBA")
            im = Image.new("RGBA", crop.size, BG + (255,))
            im.alpha_composite(crop)
            imgs.append(im.convert("RGB").convert("P", palette=Image.ADAPTIVE))
        sd = (dur * ((len(imgs) // len(dur)) + 1))[:len(imgs)]
        imgs[0].save(guides / f"{args.animation}_source.gif", save_all=True, append_images=imgs[1:],
                     duration=sd, loop=0)
        print("source gif:", guides / f"{args.animation}_source.gif")


if __name__ == "__main__":
    main()
