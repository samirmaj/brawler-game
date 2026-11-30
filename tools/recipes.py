"""Import recipes: every art step is recorded so all sprites can be rebuilt
with one command (python tools/rebuild_art.py), e.g. after an importer
improvement or a resolution change.

Each fighter gets content/<kind>/<id>/recipes.json with an ordered list of
steps: {"tool": "import_sprites", "key": "walk", "args": [...]}. Running a tool
again for the same key replaces its step in place; new keys are appended.
Edit or delete steps by hand if an animation changed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECIPE_FILE = "recipes.json"


def _portable(arg: str) -> str:
    """Paths inside the project are stored relative to it, with forward slashes."""
    p = Path(arg)
    try:
        if p.exists():
            return p.resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        pass
    return arg


def load(folder: Path) -> dict:
    p = folder / RECIPE_FILE
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"_comment": "Recorded art steps, run in order by tools/rebuild_art.py. Safe to edit.", "steps": []}


def record(folder: Path, tool: str, key: str, argv: list[str]):
    if os.environ.get("BRAWLER_REBUILD"):  # rebuild_art.py is replaying the recipe
        return
    args = [_portable(a) for a in argv if a != "--dry-run"]
    data = load(folder)
    step = {"tool": tool, "key": key, "args": args}
    for i, s in enumerate(data["steps"]):
        if s["tool"] == tool and s["key"] == key:
            data["steps"][i] = step
            break
    else:
        data["steps"].append(step)
    from engine import jsonfmt
    jsonfmt.save(folder / RECIPE_FILE, data)
