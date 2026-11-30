"""Change the game's native resolution: rescales every pixel-based value in
content/ (sizes, speeds, hitboxes, stage layout) and writes the new
resolution into content/game.json.

    python tools/rescale_content.py 384 216

Art is NOT resized here (resizing pixel art ruins it). After this, rebuild the
sprites from their raw sources at the new size:

    python tools/rebuild_art.py --all
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import jsonfmt  # noqa: E402
from engine.settings import CONTENT  # noqa: E402

FIGHTER_KEYS = ["walk_speed", "jump_velocity", "hurtbox", "shadow", "dodge_speed"]
MOVE_KEYS = ["hitbox", "knockback", "launch", "lunge", "depth_range"]
AI_KEYS = ["attack_range", "depth_tolerance", "keep_distance"]
STAGE_KEYS = ["length", "floor", "player_start"]


def scale(v, k):
    if isinstance(v, list):
        return [scale(x, k) for x in v]
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return round(v * k)
    return v


def scale_keys(d, keys, k):
    for key in keys:
        if key in d:
            d[key] = scale(d[key], k)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    new_w, new_h = int(sys.argv[1]), int(sys.argv[2])
    gpath = CONTENT / "game.json"
    game = json.loads(gpath.read_text(encoding="utf-8"))
    old_w, old_h = game.get("resolution", [640, 360])
    k = new_h / old_h
    if abs(new_w / old_w - k) > 0.01:
        print(f"note: aspect ratio changes ({old_w}x{old_h} -> {new_w}x{new_h})")
    print(f"rescaling content by {k:.3f} ({old_w}x{old_h} -> {new_w}x{new_h})")

    for folder in sorted((CONTENT / "characters").glob("*/")) + sorted((CONTENT / "enemies").glob("*/")):
        p = folder / "fighter.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        scale_keys(d, FIGHTER_KEYS, k)
        for m in d.get("moves", {}).values():
            scale_keys(m, MOVE_KEYS, k)
        if d.get("ai"):
            scale_keys(d["ai"], AI_KEYS, k)
        if "sprite_import" in d and "height" in d["sprite_import"]:
            d["sprite_import"]["height"] = round(d["sprite_import"]["height"] * k)
        jsonfmt.save(p, d)
        print("  fighter", folder.name)

    for folder in sorted((CONTENT / "stages").glob("*/")):
        p = folder / "stage.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        scale_keys(d, STAGE_KEYS, k)
        for layer in d.get("layers", []):
            scale_keys(layer, ["x", "y"], k)
        for w in d.get("waves", []):
            scale_keys(w, ["trigger_x"], k)
            for s in w.get("spawns", []):
                scale_keys(s, ["y"], k)
        jsonfmt.save(p, d)
        print("  stage", folder.name)

    game["resolution"] = [new_w, new_h]
    for e in game.get("effects", {}).values():
        scale_keys(e, ["frame_size", "anchor"], k)
    if "ui" in game:
        scale_keys(game["ui"], ["bar_inset"], k)
    # put "resolution" right after the title so it's easy to find
    ordered = {}
    for key, v in game.items():
        if key != "resolution":
            ordered[key] = v
        if key == "title":
            ordered["resolution"] = [new_w, new_h]
    jsonfmt.save(gpath, ordered)
    print(f"game.json resolution = {new_w}x{new_h}. Now rebuild the art: python tools/rebuild_art.py --all")


if __name__ == "__main__":
    main()
