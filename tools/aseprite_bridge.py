"""Edit an animation in Aseprite and bring the result back, as hand edits that survive rebuilds.

    python tools/aseprite_bridge.py open ally_edit idle      # write idle.aseprite and launch Aseprite
    python tools/aseprite_bridge.py save ally_edit idle      # after saving in Aseprite (Ctrl+S): back into the game
    python tools/aseprite_bridge.py save ally_edit walk --as walk_test   # keep it as a new animation instead
    python tools/aseprite_bridge.py save ally_edit idle --file ally_01   # you used "Save As" with another name
    python tools/aseprite_bridge.py status ally_edit         # which .aseprite files have unsaved-back work

The .aseprite file is written and read directly (the format is documented), so no Aseprite
command line is needed. What you get in Aseprite:

  * indexed colour mode with the fighter's locked palette, ordered by material ramps from
    color_rules.json (outline, hoodie, hair, skin, jacket, jeans, shoes, soles; dark to light),
    every entry named ("hoodie 3/6"), so shading ink steps along a material's shades
  * the frames with their real durations, and a tag with the animation's name
  * layer "sprite": the frames
  * layer "still (linked)": if the bottom of every frame is identical (the locked idle legs),
    that part is its own layer with linked cels: edit it once, every frame changes
  * layer "reference (not exported)": hidden, on top, the import before any hand edits, to
    compare (switch it on: it overlays the sprite at half opacity)
  Layers bottom to top: sprite, still, reference. Aseprite opens on the bottom layer, so
  you can paint straight away.

save composites the visible layers (never the reference layer, nor any layer whose name
starts with "ref"), writes the strip PNG (old one to _backup/), records your changes in the
edit layer (edits/<animation>.png) and copies changed frame durations into fighter.json.
Then promote_edits.py moves them from the practice copy to the real fighter.
Files: content/characters/<fighter>/aseprite/<animation>.aseprite
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import jsonfmt  # noqa: E402
import editlayer  # noqa: E402

DIR = "aseprite"
REF_NAME = "reference (not exported)"
STILL_NAME = "still (linked)"
MAIN_NAME = "sprite"

# ----------------------------------------------------------------------------- file format
# https://github.com/aseprite/aseprite/blob/main/docs/ase-file-specs.md

L_VISIBLE, L_EDITABLE = 1, 2


def _string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<H", len(b)) + b


def _chunk(ctype: int, data: bytes) -> bytes:
    return struct.pack("<IH", len(data) + 6, ctype) + data


def write_ase(path: Path, w: int, h: int, layers, frames, palette, tags, transparent=0, grid=16):
    """Indexed (8-bit) .aseprite.
    layers:  [{"name", "visible", "opacity"}] bottom first
    frames:  [{"duration": ms, "cels": {layer_index: ("img", x, y, uint8 HxW) | ("link", frame_index)}}]
    palette: [(r, g, b, a, name)]   index 0 is the transparent colour
    tags:    [(from, to, name)]"""
    body = b""
    for fi, fr in enumerate(frames):
        chunks = []
        if fi == 0:
            pal = struct.pack("<III", len(palette), 0, len(palette) - 1) + bytes(8)
            for r, g, b, a, name in palette:
                if name:
                    pal += struct.pack("<HBBBB", 1, r, g, b, a) + _string(name)
                else:
                    pal += struct.pack("<HBBBB", 0, r, g, b, a)
            chunks.append(_chunk(0x2019, pal))
            for ly in layers:
                flags = (L_VISIBLE if ly.get("visible", True) else 0) | L_EDITABLE
                d = struct.pack("<HHHHHHB", flags, 0, 0, 0, 0, 0, ly.get("opacity", 255)) + bytes(3)
                chunks.append(_chunk(0x2004, d + _string(ly["name"])))
        for li, cel in sorted(fr["cels"].items()):
            if cel[0] == "link":
                # Aseprite draws a linked cel at the position stored in the link itself
                src = frames[cel[1]]["cels"][li]
                d = struct.pack("<HhhBHh", li, src[1], src[2], 255, 1, 0) + bytes(5) + struct.pack("<H", cel[1])
            else:
                _, x, y, img = cel
                d = struct.pack("<HhhBHh", li, x, y, 255, 2, 0) + bytes(5)
                d += struct.pack("<HH", img.shape[1], img.shape[0])
                d += zlib.compress(np.ascontiguousarray(img, np.uint8).tobytes())
            chunks.append(_chunk(0x2005, d))
        if fi == 0 and tags:
            t = struct.pack("<H", len(tags)) + bytes(8)
            for a, b, name in tags:
                t += struct.pack("<HHBH", a, b, 0, 0) + bytes(6) + bytes((0, 0, 0)) + bytes(1) + _string(name)
            chunks.append(_chunk(0x2018, t))
        data = b"".join(chunks)
        n = len(chunks)
        body += struct.pack("<IHHH", 16 + len(data), 0xF1FA, min(n, 0xFFFF), fr["duration"]) + bytes(2) + \
            struct.pack("<I", n) + data
    header = struct.pack("<IHHHHHIHII", 128 + len(body), 0xA5E0, len(frames), w, h, 8, 1, 100, 0, 0)
    header += struct.pack("<B", transparent) + bytes(3)
    header += struct.pack("<HBBhhHH", len(palette) % 256 if len(palette) != 256 else 0, 1, 1, 0, 0, grid, grid)
    header += bytes(84)
    assert len(header) == 128
    path.write_bytes(header + body)


def read_ase(path: Path):
    """-> dict(w, h, depth, transparent, palette (N,4) uint8, layers [..], frames [{duration, cels}], tags).
    Cels: {layer_index: (x, y, opacity, pixels)} with links resolved; pixels are HxW indices
    (indexed), HxWx2 (grayscale) or HxWx4 (RGBA)."""
    buf = path.read_bytes()
    (size, magic, nframes, w, h, depth, flags, _speed, _a, _b) = struct.unpack_from("<IHHHHHIHII", buf, 0)
    if magic != 0xA5E0:
        raise ValueError(f"{path} is not an .aseprite file")
    transparent = buf[28]
    bpp = {32: 4, 16: 2, 8: 1}[depth]
    pal = np.zeros((256, 4), np.uint8)
    pal[:, 3] = 255
    layers, frames, tags = [], [], []
    off = 128
    for fi in range(nframes):
        fsize, fmagic, old_n, dur = struct.unpack_from("<IHHH", buf, off)
        new_n = struct.unpack_from("<I", buf, off + 12)[0]
        n = new_n or old_n
        p = off + 16
        cels = {}
        for _ in range(n):
            csize, ctype = struct.unpack_from("<IH", buf, p)
            d = buf[p + 6:p + csize]
            if ctype == 0x2004:
                lflags, ltype, child = struct.unpack_from("<HHH", d, 0)
                blend = struct.unpack_from("<H", d, 10)[0]
                opacity = d[12]
                ln = struct.unpack_from("<H", d, 16)[0]
                name = d[18:18 + ln].decode("utf-8", "replace")
                layers.append({"name": name, "visible": bool(lflags & L_VISIBLE), "type": ltype,
                               "child": child, "blend": blend,
                               "opacity": opacity if flags & 1 else 255})
            elif ctype == 0x2005:
                li, x, y, op, ctyp = struct.unpack_from("<HhhBH", d, 0)
                q = 16
                if ctyp == 1:
                    cels[li] = ("link", struct.unpack_from("<H", d, q)[0], x, y, op)
                elif ctyp in (0, 2):
                    cw, ch = struct.unpack_from("<HH", d, q)
                    raw = d[q + 4:] if ctyp == 0 else zlib.decompress(d[q + 4:])
                    px = np.frombuffer(raw[:cw * ch * bpp], np.uint8)
                    px = px.reshape(ch, cw) if bpp == 1 else px.reshape(ch, cw, bpp)
                    cels[li] = ("img", x, y, op, px)
            elif ctype == 0x2019:
                psize, first, last = struct.unpack_from("<III", d, 0)
                q = 20
                for i in range(first, last + 1):
                    fl, r, g, b, a = struct.unpack_from("<HBBBB", d, q)
                    q += 6
                    if fl & 1:
                        q += 2 + struct.unpack_from("<H", d, q)[0]
                    if i < 256:
                        pal[i] = (r, g, b, a)
            elif ctype == 0x2018:
                nt = struct.unpack_from("<H", d, 0)[0]
                q = 10
                for _t in range(nt):
                    a_, b_ = struct.unpack_from("<HH", d, q)
                    q += 17
                    ln = struct.unpack_from("<H", d, q)[0]
                    tags.append((a_, b_, d[q + 2:q + 2 + ln].decode("utf-8", "replace")))
                    q += 2 + ln
            p += csize
        frames.append({"duration": dur, "cels": cels})
        off += fsize
    for fr in frames:                     # resolve linked cels
        for li, c in list(fr["cels"].items()):
            if c[0] == "link":
                src = frames[c[1]]["cels"].get(li)
                if src and src[0] == "img":
                    # same image as the frame it links to, drawn at the link's own position
                    fr["cels"][li] = ("img", c[2], c[3], c[4], src[4])
    for fr in frames:
        fr["cels"] = {li: c[1:] for li, c in fr["cels"].items() if c[0] == "img"}
    return {"w": w, "h": h, "depth": depth, "transparent": transparent, "palette": pal,
            "layers": layers, "frames": frames, "tags": tags}


def composite(ase, frame_index, skip=lambda name: False):
    """RGBA uint8 (h, w, 4) of one frame: visible normal layers (and visible groups), bottom first."""
    w, h, depth = ase["w"], ase["h"], ase["depth"]
    out = np.zeros((h, w, 4), np.float32)
    visible_at = {}                       # child level -> is the group at that level visible
    warned = set()
    for li, ly in enumerate(ase["layers"]):
        parent_ok = all(visible_at.get(lv, True) for lv in range(ly["child"]))
        vis = ly["visible"] and parent_ok and not skip(ly["name"])
        visible_at[ly["child"]] = vis
        for lv in [k for k in visible_at if k > ly["child"]]:
            del visible_at[lv]
        if ly["type"] != 0 or not vis:
            continue
        cel = ase["frames"][frame_index]["cels"].get(li)
        if cel is None:
            continue
        x, y, op, px = cel
        if depth == 8:
            rgba = ase["palette"][px].copy()
            rgba[px == ase["transparent"], 3] = 0
        elif depth == 16:
            rgba = np.stack([px[..., 0]] * 3 + [px[..., 1]], -1)
        else:
            rgba = px
        if ly["blend"] != 0 and ly["name"] not in warned:
            print(f"!! layer '{ly['name']}' uses a blend mode other than Normal - composited as Normal")
            warned.add(ly["name"])
        a = rgba[..., 3:4].astype(np.float32) / 255 * (op / 255) * (ly["opacity"] / 255)
        y0, x0 = max(0, y), max(0, x)
        y1, x1 = min(h, y + rgba.shape[0]), min(w, x + rgba.shape[1])
        if y1 <= y0 or x1 <= x0:
            continue
        src = rgba[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
        sa = a[y0 - y:y1 - y, x0 - x:x1 - x]
        dst = out[y0:y1, x0:x1]
        da = dst[..., 3:4] / 255
        oa = sa + da * (1 - sa)
        dst[..., :3] = np.where(oa > 0, (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(oa, 1e-6), 0)
        dst[..., 3:4] = oa * 255
    return (out + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------- fighter side

def find(fighter):
    from import_sprites import find_fighter
    return find_fighter(fighter)


def ordered_palette(folder, strip):
    """[(r, g, b, a, name)] with index 0 transparent, then material ramps dark -> light."""
    import pixelart
    pal = pixelart.load_palette(folder)
    cols = [] if pal is None else [tuple(int(v) for v in ((pal * 255 + 0.5) if pal.max() <= 1 else pal)[i])
                                   for i in range(len(pal))]
    used = {tuple(c) for c in strip[strip[..., 3] > 0][:, :3].tolist()}
    extra = sorted(used - set(cols))
    lum = lambda c: c[0] * 0.299 + c[1] * 0.587 + c[2] * 0.114  # noqa: E731
    out, seen = [(0, 0, 0, 0, "transparent")], set()
    rules_p = folder / "color_rules.json"
    groups = []
    if rules_p.exists():
        rules = json.loads(rules_p.read_text(encoding="utf-8"))
        unhex = lambda s: (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))  # noqa: E731
        groups.append(("outline", [unhex(c) for c in rules.get("everywhere", [])]))
        groups += [(m, [unhex(c) for c in cs]) for m, cs in rules.get("materials", {}).items()]
    for name, cs in groups:
        cs = sorted([c for c in cs if c in cols and c not in seen], key=lum)
        for i, c in enumerate(cs, 1):
            out.append((*c, 255, f"{name} {i}/{len(cs)}"))
            seen.add(c)
    for c in sorted([c for c in cols if c not in seen], key=lum):
        out.append((*c, 255, "other"))
        seen.add(c)
    for c in extra:
        out.append((*c, 255, "not in palette"))
    if len(out) > 256:
        sys.exit(f"{len(out) - 1} colours - more than an indexed sprite can hold (255)")
    if extra:
        print(f"!! {len(extra)} colour(s) in the sprite aren't in palette.json - added as 'not in palette'")
    return out


def to_indices(rgba, palette):
    lut = {(r, g, b): i for i, (r, g, b, a, _n) in enumerate(palette) if i}
    key = rgba[..., :3].reshape(-1, 3)
    idx = np.zeros(len(key), np.uint8)
    solid = rgba[..., 3].reshape(-1) > 0
    for i in np.nonzero(solid)[0]:
        idx[i] = lut[tuple(int(v) for v in key[i])]
    return idx.reshape(rgba.shape[:2])


def crop_cel(img):
    ys, xs = np.nonzero(img)
    if not len(ys):
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return int(x0), int(y0), img[y0:y1, x0:x1]


def anim_info(folder, name):
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    if name not in raw["animations"]:
        sys.exit(f"no animation '{name}' in {folder.name}")
    a = raw["animations"][name]
    n = a["frames"]
    dur = a.get("durations") or [round(1000 / a.get("fps", 12))] * n
    return raw, a, n, list(dur)


def aseprite_exe():
    cands = [os.environ.get("ASEPRITE", "")]
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                 os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):
        cands += [os.path.join(base, "Aseprite", "Aseprite.exe"),
                  os.path.join(base, "Steam", "steamapps", "common", "Aseprite", "Aseprite.exe")]
    found = shutil.which("aseprite")
    if found:
        cands.insert(0, found)
    return next((c for c in cands if c and os.path.exists(c)), None)


def cmd_open(fighter, name, launch=True, fresh=False, grid=16):
    folder = find(fighter)
    raw, a, n, dur = anim_info(folder, name)
    fw, fh = raw["frame_size"]
    png = folder / a["file"]
    ase_p = folder / DIR / f"{name}.aseprite"
    if ase_p.exists() and not fresh and ase_p.stat().st_mtime > png.stat().st_mtime + 1:
        print(f"{ase_p.name} has work that isn't saved back yet - opening it as it is "
              f"(save it back first, or use --fresh to start over from the PNG)")
    else:
        strip = np.asarray(Image.open(png).convert("RGBA"))
        frames_rgba = [strip[:, i * fw:(i + 1) * fw] for i in range(n)]
        pal = ordered_palette(folder, strip)
        idx = [to_indices(f, pal) for f in frames_rgba]
        # bottom band identical in every frame (e.g. the locked idle legs) -> linked layer
        still_y = fh
        if n > 1:
            same = [all(np.array_equal(idx[0][y], f[y]) for f in idx[1:]) for y in range(fh)]
            y = fh
            while y > 0 and same[y - 1]:
                y -= 1
            if fh - y >= 12 and idx[0][y:].any():
                still_y = y
        layers = []
        pp = editlayer.pristine_path(folder, a["file"])
        ref = None
        if pp.exists():
            ref_strip = np.asarray(Image.open(pp).convert("RGBA"))
            ref_strip = editlayer._fit(ref_strip, strip.shape)
            # the reference may hold colours the palette lacks: nearest palette entry
            pal_rgb = np.array([p[:3] for p in pal[1:]], np.int32)
            k = ref_strip[..., :3].reshape(-1, 3).astype(np.int32)
            near = ((k[:, None] - pal_rgb[None]) ** 2).sum(-1).argmin(1) + 1
            ref = np.where(ref_strip[..., 3].reshape(-1) > 0, near, 0).astype(np.uint8).reshape(ref_strip.shape[:2])
        # Aseprite makes the BOTTOM layer active when it opens a file: "sprite" goes first,
        # the hidden reference last (on top, so switching it on overlays the original)
        li_main = len(layers)
        layers.append({"name": MAIN_NAME, "visible": True})
        li_still = None
        if still_y < fh:
            li_still = len(layers)
            layers.append({"name": STILL_NAME, "visible": True})
        li_ref = None
        if ref is not None:
            li_ref = len(layers)
            layers.append({"name": REF_NAME, "visible": False, "opacity": 128})
        frames = []
        for i in range(n):
            cels = {}
            if ref is not None:
                c = crop_cel(ref[:, i * fw:(i + 1) * fw])
                if c:
                    cels[li_ref] = ("img", *c)
            body = idx[i].copy()
            body[still_y:] = 0
            c = crop_cel(body)
            if c:
                cels[li_main] = ("img", *c)
            if li_still is not None:
                if i == 0:
                    st = np.zeros_like(idx[0])
                    st[still_y:] = idx[0][still_y:]
                    cels[li_still] = ("img", *crop_cel(st))
                else:
                    cels[li_still] = ("link", 0)
            frames.append({"duration": int(dur[i]), "cels": cels})
        ase_p.parent.mkdir(exist_ok=True)
        write_ase(ase_p, fw, fh, layers, frames, pal, [(0, n - 1, name)], grid=grid)
        st = png.stat()                   # same time as the PNG: only a save in Aseprite counts as new work
        os.utime(ase_p, (st.st_atime, st.st_mtime))
        print(f"wrote {ase_p}  ({n} frames, {len(pal) - 1} colours"
              + (f", rows {still_y}+ shared in '{STILL_NAME}'" if li_still is not None else "") + ")")
    if launch:
        exe = aseprite_exe()
        if exe:
            subprocess.Popen([exe, str(ase_p)])
            print(f"opened in Aseprite - paint, Ctrl+S, then: python tools/aseprite_bridge.py save {fighter} {name}")
        else:
            print("Aseprite not found (set the ASEPRITE environment variable to Aseprite.exe) - open the file by hand")


def cmd_save(fighter, name, as_name=None, file=None):
    folder = find(fighter)
    raw, a, n, dur = anim_info(folder, name)
    fw, fh = raw["frame_size"]
    ase_p = folder / DIR / f"{name}.aseprite"
    if file:                              # saved under another name in Aseprite ("Save As")
        ase_p = Path(file) if Path(file).suffix else folder / DIR / f"{file}.aseprite"
        print(f"reading {ase_p.name}")
    if not ase_p.exists():
        sys.exit(f"no {ase_p} - run open first")
    ase = read_ase(ase_p)
    if (ase["w"], ase["h"]) != (fw, fh):
        sys.exit(f"canvas is {ase['w']}x{ase['h']}, the game's frames are {fw}x{fh} - don't resize the canvas")
    m = len(ase["frames"])
    if m != n and not as_name:
        sys.exit(f"the file has {m} frames, '{name}' has {n}. Added or removed frames can't become hand edits "
                 f"(those are kept per frame). Save it as a new animation:  save {fighter} {name} --as {name}_v2")
    skip = lambda ln: ln.lower().startswith("ref")  # noqa: E731
    frames = [composite(ase, i, skip) for i in range(m)]
    semi = sum(int(((f[..., 3] > 0) & (f[..., 3] < 255)).sum()) for f in frames)
    if semi:
        print(f"!! {semi} half-transparent px (layer/cel opacity or soft brush) - made solid")
    strip = np.concatenate(frames, 1)
    strip[..., 3] = np.where(strip[..., 3] > 0, 255, 0)
    new_dur = [int(fr["duration"]) for fr in ase["frames"]]
    target = as_name or name
    if as_name:
        entry = dict(a)
        entry.update({"file": f"{as_name}.png", "frames": m, "durations": new_dur})
        entry.pop("fps", None)
        entry["status"] = "draft"
        raw["animations"][as_name] = entry
        png = folder / entry["file"]
        if png.exists():
            bdir = folder / "_backup"
            bdir.mkdir(exist_ok=True)
            shutil.copy2(png, bdir / f"{png.stem}_{time.strftime('%Y%m%d_%H%M%S')}{png.suffix}")
        Image.fromarray(strip, "RGBA").save(png)
        jsonfmt.save(folder / "fighter.json", raw)
        print(f"saved as new animation '{as_name}' ({m} frames) -> {png.name}")
        return
    png = folder / a["file"]
    before = np.asarray(Image.open(png).convert("RGBA"))
    bdir = folder / "_backup"
    bdir.mkdir(exist_ok=True)
    shutil.copy2(png, bdir / f"{png.stem}_{time.strftime('%Y%m%d_%H%M%S')}{png.suffix}")
    Image.fromarray(strip, "RGBA").save(png)
    changed = int((editlayer._fit(before, strip.shape) != strip).any(-1).sum())
    e = editlayer.capture(folder, png.name)
    print(f"{target}: {changed} px changed in this save; {editlayer.count(e) if e is not None else 0} "
          f"hand-edited px in total (edits/{png.name})")
    if new_dur != list(dur):
        a["durations"] = new_dur
        a.pop("fps", None)
        print(f"durations changed: {dur} -> {new_dur} ms (fighter.json)")
    if a.get("status") == "approved":
        a["status"] = "draft"
    jsonfmt.save(folder / "fighter.json", raw)
    t = time.time()                       # the PNG is now newer than the .aseprite: "saved back"
    os.utime(png, (t, t))


def cmd_status(fighter):
    folder = find(fighter)
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    d = folder / DIR
    files = sorted(d.glob("*.aseprite")) if d.exists() else []
    if not files:
        print("no .aseprite files yet")
    for f in files:
        a = raw["animations"].get(f.stem)
        png = folder / a["file"] if a else None
        state = "no such animation" if not a else \
            ("NOT saved back yet" if f.stat().st_mtime > png.stat().st_mtime + 1 else "saved back")
        print(f"  {f.stem:12s} {state}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["open", "save", "status"])
    ap.add_argument("fighter")
    ap.add_argument("animation", nargs="?")
    ap.add_argument("--no-launch", action="store_true", help="open: only write the file")
    ap.add_argument("--grid", type=int, default=16,
                    help="open: Aseprite's grid size (2 for native x2 sprites: View > Grid shows the Codex pixels)")
    ap.add_argument("--fresh", action="store_true", help="open: rewrite the file from the PNG even if it has newer work")
    ap.add_argument("--as", dest="as_name", help="save: write a new animation with this name instead")
    ap.add_argument("--file", help="save: read this .aseprite instead of <animation>.aseprite "
                                   "(a name in the aseprite folder, e.g. ally_01, or a path)")
    args = ap.parse_args()
    if args.command == "status":
        cmd_status(args.fighter)
    elif not args.animation:
        sys.exit("which animation?")
    elif args.command == "open":
        cmd_open(args.fighter, args.animation, not args.no_launch, args.fresh, args.grid)
    else:
        cmd_save(args.fighter, args.animation, args.as_name, args.file)


if __name__ == "__main__":
    main()
