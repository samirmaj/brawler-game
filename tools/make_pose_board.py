"""Make a pose board: a layout image to give Flow as a reference, so every
generated pose comes out at the same size, on the same ground line, with
space between poses - and in the same pixel size as the game's sprites.

    python tools/make_pose_board.py hero 4
    python tools/make_pose_board.py brute 3 --no-anchor
    python tools/make_pose_board.py hero 4 --anchor-anim knockout --anchor-frame 1

Writes raw/boards/<fighter>_<n>poses.png (2048x1536 by default):
  * flat green background, one cell per pose
  * faint guide lines per cell: ground line and head-top line
  * cell 1: the fighter's approved idle sprite (or another frame), enlarged
    with its real pixels visible - Flow copies its look, size and pixel size
The guide lines are a green close to the background, so the importer removes
them together with the background.

Prompt tip: "use the attached image as the layout: pose 1 is the reference,
draw the other poses in the empty cells at exactly the same size, standing on
the faint ground lines".
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.settings import ROOT  # noqa: E402
from import_sprites import find_fighter  # noqa: E402

BG = (0, 255, 0)
GUIDE = (32, 224, 32)  # close enough to BG to be keyed out with it


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fighter")
    ap.add_argument("poses", type=int, help="number of cells, including the reference in cell 1")
    ap.add_argument("--size", default="2048x1536")
    ap.add_argument("--no-anchor", action="store_true", help="leave cell 1 empty too")
    ap.add_argument("--anchor-anim", default="idle")
    ap.add_argument("--anchor-frame", type=int, default=1)
    ap.add_argument("--bg", default="#00ff00", help="background colour (use #ff00ff for green-clad characters)")
    args = ap.parse_args()

    W, H = (int(v) for v in args.size.lower().split("x"))
    bg = tuple(int(args.bg.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    guide = tuple(min(255, max(0, c - 32 if c > 128 else c + 32)) for c in bg)
    folder = find_fighter(args.fighter)
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    char_h = raw.get("sprite_import", {}).get("height", 100)

    n = args.poses
    cell_w = W // n
    ground = round(H * 0.86)
    # the character fills ~68% of the board height; integer zoom keeps pixels square
    zoom = max(1, int(H * 0.68 / char_h))
    head = ground - char_h * zoom

    board = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(board)
    for i in range(n):
        x0 = i * cell_w
        m = round(cell_w * 0.06)
        d.line([(x0 + m, ground), (x0 + cell_w - m, ground)], fill=guide, width=3)
        d.line([(x0 + m, head), (x0 + cell_w - m, head)], fill=guide, width=1)
    if not args.no_anchor:
        a = raw["animations"].get(args.anchor_anim)
        if not a or not (folder / a["file"]).exists():
            sys.exit(f"no imported '{args.anchor_anim}' animation to use as the reference (or use --no-anchor)")
        fw, fh = raw["frame_size"]
        ax, ay = raw["anchor"]
        k = args.anchor_frame - 1
        frame = Image.open(folder / a["file"]).convert("RGBA").crop((k * fw, 0, (k + 1) * fw, fh))
        big = frame.resize((fw * zoom, fh * zoom), Image.NEAREST)
        px = cell_w // 2 - ax * zoom
        py = ground - ay * zoom
        board.paste(big, (px, py), big)
    out = ROOT / "raw" / "boards" / f"{args.fighter}_{n}poses.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    board.save(out)
    print(f"wrote {out.relative_to(ROOT)} ({W}x{H}, {n} cells, reference drawn at {zoom}x = "
          f"{char_h * zoom}px tall, pixels {zoom}x{zoom})")


if __name__ == "__main__":
    main()
