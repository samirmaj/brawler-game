"""Make a practice copy of a fighter, and move hand edits from the copy to the real one.

    python tools/promote_edits.py --copy ally_v2 ally_edit       # make the practice copy
    python tools/promote_edits.py ally_edit ally_v2 idle          # move the copy's idle edits over
    python tools/promote_edits.py ally_edit ally_v2               # every animation edited in the copy

The copy (content/characters/<copy>/) has the same sprites but no recipes, so nothing you
do there touches the real fighter. Paint in it with the viewer (E). When you like the
result, the second command takes exactly the pixels you changed in the copy and adds them
to the real fighter's edit layer (edits/<animation>.png), so they survive every rebuild.
Pixels you didn't touch in the copy stay as they are in the real fighter.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import jsonfmt  # noqa: E402
from engine.settings import CONTENT  # noqa: E402
import editlayer  # noqa: E402
from import_sprites import find_fighter  # noqa: E402


def make_copy(src_id, dst_id):
    src = find_fighter(src_id)
    dst = src.parent / dst_id
    if dst.exists():
        sys.exit(f"{dst} already exists - delete it first or pick another name")
    dst.mkdir()
    raw = json.loads((src / "fighter.json").read_text(encoding="utf-8"))
    for a in raw["animations"].values():
        p = src / a["file"]
        if p.exists():
            shutil.copy2(p, dst / a["file"])
            (dst / editlayer.IMPORT_DIR).mkdir(exist_ok=True)
            shutil.copy2(p, dst / editlayer.IMPORT_DIR / a["file"])   # what the copy started from
    for extra in ("palette.json", "face_parts.json", raw.get("portrait") or ""):
        if extra and (src / extra).exists():
            shutil.copy2(src / extra, dst / extra)
    raw["name"] = f"{raw.get('name', src_id)} (practice copy)"
    raw["_comment"] = (f"PRACTICE COPY of '{src_id}': paint here freely. Move the edits to the real "
                       f"fighter with: python tools/promote_edits.py {dst_id} {src_id}")
    jsonfmt.save(dst / "fighter.json", raw)
    print(f"copy: {dst}")
    print(f"edit it:  python tools/viewer.py {dst_id}")


def promote(src_id, dst_id, names):
    src, dst = find_fighter(src_id), find_fighter(dst_id)
    raw_s = json.loads((src / "fighter.json").read_text(encoding="utf-8"))
    raw_d = json.loads((dst / "fighter.json").read_text(encoding="utf-8"))
    names = names or [n for n in raw_s["animations"] if n in raw_d["animations"]]
    moved = 0
    for name in names:
        file_s, file_d = raw_s["animations"][name]["file"], raw_d["animations"][name]["file"]
        e = editlayer.capture(src, file_s)            # what you changed in the copy
        if e is None or not editlayer.count(e):
            continue
        cur = editlayer.capture(dst, file_d)            # edits the real fighter already has
        merged = e if cur is None else np.where(e[..., 3:4] > 0, e, editlayer._fit(cur, e.shape))
        ep = editlayer.edits_path(dst, file_d)
        ep.parent.mkdir(exist_ok=True)
        Image.fromarray(merged.astype(np.uint8), "RGBA").save(ep)
        pp = editlayer.pristine_path(dst, file_d)
        base = np.asarray(Image.open(pp if pp.exists() else dst / file_d).convert("RGBA"))
        if not pp.exists():
            pp.parent.mkdir(exist_ok=True)
            Image.fromarray(base, "RGBA").save(pp)
        Image.fromarray(editlayer.apply(base, merged), "RGBA").save(dst / file_d)
        if raw_d["animations"][name].get("status") == "approved":
            raw_d["animations"][name]["status"] = "draft"
        print(f"{name}: {editlayer.count(e)} edited px moved to {dst_id} (kept in {dst_id}/edits/{file_d})")
        moved += 1
    jsonfmt.save(dst / "fighter.json", raw_d)
    if not moved:
        print("no edits found in the copy")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copy", nargs=2, metavar=("FROM", "NEW"), help="make a practice copy")
    ap.add_argument("source", nargs="?")
    ap.add_argument("target", nargs="?")
    ap.add_argument("animations", nargs="*")
    args = ap.parse_args()
    if args.copy:
        make_copy(*args.copy)
    elif args.source and args.target:
        promote(args.source, args.target, args.animations)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
