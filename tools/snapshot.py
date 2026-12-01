"""Snapshots of a fighter folder: try something, and go back if you don't like it.

    python tools/snapshot.py save ally_edit before_hood_copy     # take a snapshot
    python tools/snapshot.py list ally_edit                      # what snapshots exist
    python tools/snapshot.py restore ally_edit before_hood_copy  # go back to it

A snapshot is a full copy of content/characters/<fighter>/ (sprites, edit layer, import
copies, .aseprite files, fighter.json, recipes...) in backups/snapshots/<fighter>/<name>/.
Restoring first takes an automatic snapshot "before_restore_<time>", so a restore can be
undone too. backups/ isn't in git: snapshots are local. For a restore point on GitHub,
commit instead.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.settings import ROOT  # noqa: E402
from import_sprites import find_fighter  # noqa: E402

IGNORE = shutil.ignore_patterns("_backup", "__pycache__")


def snap_dir(fighter):
    return ROOT / "backups" / "snapshots" / fighter


def save(fighter, name):
    src = find_fighter(fighter)
    dst = snap_dir(fighter) / name
    if dst.exists():
        sys.exit(f"snapshot '{name}' exists already - pick another name")
    shutil.copytree(src, dst, ignore=IGNORE)
    n = sum(1 for p in dst.rglob("*") if p.is_file())
    print(f"snapshot '{name}': {n} files -> {dst}")


def restore(fighter, name):
    src = snap_dir(fighter) / name
    if not src.exists():
        sys.exit(f"no snapshot '{name}' (see: python tools/snapshot.py list {fighter})")
    dst = find_fighter(fighter)
    save(fighter, f"before_restore_{time.strftime('%Y%m%d_%H%M%S')}")
    keep = dst / "_backup"
    for p in dst.iterdir():
        if p == keep:
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    for p in src.iterdir():
        (shutil.copytree(p, dst / p.name) if p.is_dir() else shutil.copy2(p, dst / p.name))
    print(f"restored '{name}' into {dst}")


def show(fighter):
    d = snap_dir(fighter)
    snaps = sorted(d.iterdir(), key=lambda p: p.stat().st_mtime) if d.exists() else []
    if not snaps:
        print("no snapshots yet")
    for p in snaps:
        print(f"  {time.strftime('%Y-%m-%d %H:%M', time.localtime(p.stat().st_mtime))}  {p.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["save", "restore", "list"])
    ap.add_argument("fighter")
    ap.add_argument("name", nargs="?")
    args = ap.parse_args()
    if args.command == "list":
        show(args.fighter)
    elif not args.name:
        sys.exit("give the snapshot a name")
    elif args.command == "save":
        save(args.fighter, args.name)
    else:
        restore(args.fighter, args.name)


if __name__ == "__main__":
    main()
