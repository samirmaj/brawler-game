"""Scaffold a new character or enemy by copying an existing one's JSON.

    python tools/new_fighter.py enemy brute              # copies enemies/thug
    python tools/new_fighter.py enemy brute --from thug
    python tools/new_fighter.py character rival --from hero

The new folder gets its own placeholder art in random colors. Then edit its
fighter.json (stats, moves) and replace the PNGs with real art.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTENT = ROOT / "content"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["enemy", "character"])
    ap.add_argument("id", help="folder name, lowercase, no spaces (e.g. brute)")
    ap.add_argument("--from", dest="src", help="existing fighter id to copy")
    ap.add_argument("--name", help="display name (default: id capitalized)")
    args = ap.parse_args()

    kind_dir = CONTENT / ("enemies" if args.kind == "enemy" else "characters")
    src_id = args.src or ("thug" if args.kind == "enemy" else "hero")
    src = next((d / src_id for d in (CONTENT / "enemies", CONTENT / "characters") if (d / src_id / "fighter.json").exists()), None)
    if src is None:
        sys.exit(f"No fighter called '{src_id}'")
    dst = kind_dir / args.id
    if dst.exists():
        sys.exit(f"{dst} already exists")

    data = json.loads((src / "fighter.json").read_text(encoding="utf-8"))
    data["name"] = args.name or args.id.replace("_", " ").title()
    rnd = lambda: [random.randint(40, 230) for _ in range(3)]
    data.setdefault("placeholder", {})["colors"] = {"shirt": rnd(), "pants": rnd(), "hair": rnd()}
    if args.kind == "enemy" and "ai" not in data:
        data["ai"] = {"moves": [next(iter(data.get("moves", {"punch": 0})))]}
    if args.kind == "character":
        data.pop("ai", None)
    dst.mkdir(parents=True)
    (dst / "fighter.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"created {dst.relative_to(ROOT)}/fighter.json")
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_placeholders.py"), args.id], check=False)
    if args.kind == "enemy":
        print(f'\nNext: add  {{ "enemy": "{args.id}", "side": "right" }}  to a wave in content/stages/<stage>/stage.json')
    else:
        print(f'\nNext: set  "player": "{args.id}"  in content/game.json to play as it')


if __name__ == "__main__":
    main()
