"""Rebuild fighters' art from their raw sources by replaying recipes.json.

    python tools/rebuild_art.py hero              # one fighter
    python tools/rebuild_art.py hero brute
    python tools/rebuild_art.py --all
    python tools/rebuild_art.py hero --list       # show the steps without running them
    python tools/rebuild_art.py hero --fresh-palette   # re-create the locked palette too

Every import_sprites / patch_frame / auto_hitbox / import_portrait run is
recorded in the fighter's recipes.json, so this reproduces all of its sprites
exactly - after an importer improvement, a resolution change, or new raw art
for one pose. Steps run in their recorded order; edit recipes.json to change
or remove a step.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.settings import CONTENT, ROOT  # noqa: E402
import recipes  # noqa: E402
from pixelart import PALETTE_FILE  # noqa: E402

SHOW = ("wrote", "!!", "color rules", "re-applied", "palette:", "cleanup:", "patched", "hitbox", "Error", "error", "Traceback")


def fighters(names, all_):
    found = {}
    for kind in ("characters", "enemies"):
        for f in sorted((CONTENT / kind).glob("*/")):
            if (f / "fighter.json").exists():
                found[f.name] = f
    if all_:
        return list(found.values())
    missing = [n for n in names if n not in found]
    if missing:
        sys.exit(f"unknown fighter(s): {', '.join(missing)}")
    return [found[n] for n in names]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--fresh-palette", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="show every line the tools print")
    args = ap.parse_args()
    if not args.fighter and not args.all:
        sys.exit(__doc__)

    env = dict(os.environ, BRAWLER_REBUILD="1")
    for folder in fighters(args.fighter, args.all):
        steps = recipes.load(folder)["steps"]
        print(f"== {folder.name}: {len(steps)} step(s)")
        if not steps:
            print("   (no recipes.json yet - import something first)")
            continue
        if args.list:
            for i, s in enumerate(steps, 1):
                print(f"   {i:2d}. {s['tool']:15s} {s['key']:22s} {' '.join(s['args'])}")
            continue
        if args.fresh_palette and (folder / PALETTE_FILE).exists():
            (folder / PALETTE_FILE).unlink()
            print("   palette.json removed - the first import re-creates it")
        for i, s in enumerate(steps, 1):
            print(f"   {i:2d}. {s['tool']} {s['key']}")
            r = subprocess.run([sys.executable, str(ROOT / "tools" / f"{s['tool']}.py"), *s["args"]],
                               cwd=ROOT, env=env, capture_output=True, text=True)
            for line in (r.stdout + r.stderr).splitlines():
                if args.verbose or any(k in line for k in SHOW):
                    print("       " + line.strip())
            if r.returncode != 0:
                sys.exit(f"   step {i} failed - fix it (or its line in {folder.name}/recipes.json) and run again")
    print("done")


if __name__ == "__main__":
    main()
