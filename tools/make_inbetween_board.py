"""Make a reference board for drawing in-between frames (for Codex / Nano / by hand).

Takes the key poses of an animation from a sheet, puts them on a green board with
an empty cell between every two keys. Each empty cell shows a faint ghost of its
two neighbours, so the generator (or you) sees exactly what to draw there: the
pose halfway between. A 4-key walk becomes a smooth 8-frame walk.

    python tools/make_inbetween_board.py raw/ally-art/ally-walk01.png --order 1,2,3,6 --name ally_walk
    python tools/make_inbetween_board.py raw/ally-art/roxy-punch-green.png --order 1,2,4,6 --name ally_punch --once

Writes raw/boards/<name>_inbetween.png and <name>_inbetween_prompt.txt (a prompt to
paste along with the board). Loops (default) get an in-between after the last key
too, back to the first; --once doesn't.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.settings import ROOT  # noqa: E402
from import_sprites import clean_specks, despill_edges, detect_frames, remove_background  # noqa: E402

GREEN = (0, 255, 0)


def font(size):
    for f in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet")
    ap.add_argument("--order", required=True, help="key poses in order, e.g. 1,2,3,6 (1-based, as detected)")
    ap.add_argument("--name", required=True, help="output name, e.g. ally_walk")
    ap.add_argument("--once", action="store_true", help="not a loop: no in-between after the last key")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--labels", help="names for the keys, comma separated (e.g. contact,push off,passing,reach)")
    args = ap.parse_args()

    src = np.asarray(Image.open(args.sheet).convert("RGBA")).astype(np.float32) / 255
    keyed, bg = remove_background(src, None, 0.25, despill=False)
    keyed[..., 3] = clean_specks(keyed[..., 3])
    if bg is not None:
        keyed = despill_edges(keyed, bg)
    found = detect_frames(keyed[..., 3], None)
    order = [int(v) - 1 for v in args.order.split(",")]
    keys = []
    for i in order:
        (r0, r1, c0, c1), own = found[i]
        c = keyed[r0:r1, c0:c1].copy()
        if own is not None:
            c[..., 3] *= own
        keys.append((np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8))
    labels = args.labels.split(",") if args.labels else [f"pose {i + 1}" for i in order]

    # sequence: key, in-between, key, in-between ...
    seq = []
    for k in range(len(keys)):
        seq.append(("key", k))
        if k + 1 < len(keys) or not args.once:
            seq.append(("mid", k))
    H = max(k.shape[0] for k in keys)
    W = max(k.shape[1] for k in keys)
    cw, ch = int(W * 1.25), int(H * 1.18) + 60
    cols = args.cols
    rows = -(-len(seq) // cols)
    board = Image.new("RGB", (cw * cols, ch * rows), GREEN)
    d = ImageDraw.Draw(board)
    f = font(max(18, H // 18))
    base = int(H * 1.08)                              # feet line inside each cell

    def head_x(kimg):
        a = kimg[..., 3] > 127
        top = a[: max(1, kimg.shape[0] // 5)]
        return float(np.nonzero(top)[1].mean())

    def place(img: Image.Image, cx, cy, kimg):
        # every pose lined up on its head, so the body stays put from cell to cell (walk in place)
        x = int(cx + cw * 0.5 - head_x(kimg))
        y = cy + base - kimg.shape[0]
        board.paste(img, (x, y), img)

    def ghost(k, shade, width):
        """The pose as an outline only: a guide, not art. Two neighbours stay readable."""
        a = keys[k][..., 3] > 127
        from scipy import ndimage
        edge = a & ~ndimage.binary_erosion(a, iterations=width)
        g = np.zeros(keys[k].shape, np.uint8)
        g[edge, :3] = shade
        g[edge, 3] = 255
        return Image.fromarray(g, "RGBA")

    for n, (kind, k) in enumerate(seq):
        cx, cy = (n % cols) * cw, (n // cols) * ch
        frame_no = n + 1
        if kind == "key":
            place(Image.fromarray(keys[k], "RGBA"), cx, cy, keys[k])
            text = f"{frame_no}. KEY: {labels[k].upper()}"
        else:
            nxt = (k + 1) % len(keys)
            place(ghost(k, (0, 150, 0), 4), cx, cy, keys[k])        # frame before: lighter, thick
            place(ghost(nxt, (0, 90, 0), 2), cx, cy, keys[nxt])     # frame after: darker, thin
            prev_no = frame_no - 1
            next_no = frame_no + 1 if frame_no < len(seq) else 1
            text = f"{frame_no}. DRAW: HALFWAY {prev_no} > {next_no}"
        tw = d.textlength(text, font=f)
        d.text((cx + (cw - tw) / 2, cy + base + 14), text, fill=(0, 0, 0), font=f)

    out = ROOT / "raw" / "boards" / f"{args.name}_inbetween.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    board.save(out)
    n_mid = sum(1 for kind, _ in seq if kind == "mid")
    prompt = f"""Use the attached image as the layout and style reference.

It is a {len(seq)}-frame {'looping ' if not args.once else ''}animation of the character, read left to right, top to bottom.
The cells marked KEY are finished frames: redraw them exactly as they are (same pose, same size,
same pixel size, same colours, same position on the ground line).
The {n_mid} cells marked DRAW show two dark-green outlines: the frame before (thick, lighter
outline) and the frame after (thin, darker outline).
In each of those cells draw the character in the pose exactly halfway between those two frames:
legs, arms, head and hips halfway, feet on the same ground line, same size and pixel size.
Body parts that don't move between the two neighbours must stay pixel-identical (hood, hair,
face, jacket). Only the moving limbs change.

Output: all {len(seq)} frames in the same grid ({cols} per row), flat pure green background (#00FF00),
no ghosts, no text, no labels, no shadows, no ground line. 16-bit pixel art, crisp pixels, no blur.
"""
    out.with_name(f"{args.name}_inbetween_prompt.txt").write_text(prompt, encoding="utf-8")
    print("board:", out)
    print("prompt:", out.with_name(f"{args.name}_inbetween_prompt.txt"))


if __name__ == "__main__":
    main()
