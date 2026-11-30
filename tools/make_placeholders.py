"""Write placeholder PNGs/WAVs for anything in content/ that has no file yet.

    python tools/make_placeholders.py            # only fills in missing files
    python tools/make_placeholders.py --guides   # also writes art_guides/ reference strips
    python tools/make_placeholders.py --force    # overwrite existing art (careful!)

Placeholders have the exact frame size and feet position the JSON expects, so
they're the easiest starting point: open one, paint over it, save.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pygame  # noqa: E402

from engine import placeholder_art  # noqa: E402
from engine.content import Content, ContentError  # noqa: E402
from engine.settings import CONTENT, GUIDES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    ap.add_argument("--guides", action="store_true", help="also write hitbox/anchor guide strips to art_guides/")
    ap.add_argument("only", nargs="*", help="limit to these fighter/stage ids")
    args = ap.parse_args()
    pygame.init()
    try:
        content = Content.load()
    except ContentError as e:
        sys.exit(f"Content error: {e}")

    written = 0
    for fid, fd in content.fighters.items():
        if args.only and fid not in args.only:
            continue
        for anim in fd.animations.values():
            path = fd.folder / anim.file
            if args.force or not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                pygame.image.save(placeholder_art.render_strip(fd, anim), str(path))
                print("wrote", path.relative_to(CONTENT.parent))
                written += 1
            if args.guides:
                g = GUIDES / fid / f"{anim.name}_guide.png"
                g.parent.mkdir(parents=True, exist_ok=True)
                pygame.image.save(placeholder_art.render_guide(fd, anim), str(g))
    for sid, sd in content.stages.items():
        if args.only and sid not in args.only:
            continue
        for ld in sd.layers:
            path = sd.folder / ld.file
            if args.force or not path.exists():
                pygame.image.save(placeholder_art.stage_layer(ld.placeholder, sd.length), str(path))
                print("wrote", path.relative_to(CONTENT.parent))
                written += 1
    for edef in content.effects.values():
        path = CONTENT / edef.file
        if args.force or not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(placeholder_art.render_effect(edef), str(path))
            print("wrote", path.relative_to(CONTENT.parent))
            written += 1
    ui = content.game.ui
    for rel, maker in ((ui.portrait_frame, placeholder_art.ui_portrait_frame),
                       (ui.bar_frame, placeholder_art.ui_bar_frame), (ui.go_sign, placeholder_art.ui_go_sign)):
        path = CONTENT / rel
        if args.force or not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(maker(), str(path))
            print("wrote", path.relative_to(CONTENT.parent))
            written += 1
    placeholder_art.write_placeholder_sfx(CONTENT / "sfx", force=args.force)
    print(f"done - {written} image(s) written" + (f", guides in {GUIDES}" if args.guides else ""))


if __name__ == "__main__":
    main()
