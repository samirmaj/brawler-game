"""Turn a short video (e.g. a Veo clip of a character walking in place on a
green screen) into an animation: finds the loop, picks evenly spaced frames,
then imports them like a sprite sheet (snap, palette, outline, alignment).

    python tools/import_video.py raw/video/ally_walk.mp4 hero walk --frames 6
    python tools/import_video.py raw/video/ally_walk.mp4 hero walk --frames 6 --start 0.5 --end 3.0 -- --height 100 --fps 8

Everything after "--" is passed on to import_sprites.py (height, fps, align ...).

How it works:
  1. reads the clip (between --start and --end seconds), keys out the background
  2. --loop (default): finds the two most similar frames at least --min-cycle
     apart = one full cycle; otherwise uses the whole range
  3. picks --frames evenly spaced frames from that cycle
  4. lays them out side by side on green in raw/video/<fighter>_<animation>_sheet.png
     and runs import_sprites.py on that sheet
Recorded in the fighter's recipes.json like every other import.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.settings import ROOT  # noqa: E402
from import_sprites import clean_specks, find_fighter, parse_color, remove_background  # noqa: E402
import recipes  # noqa: E402


def read_frames(path, start, end, step):
    import imageio.v2 as imageio
    reader = imageio.get_reader(path)
    meta = reader.get_meta_data()
    fps = meta.get("fps", 24)
    frames = []
    for i, frame in enumerate(reader):
        t = i / fps
        if t < start:
            continue
        if end is not None and t > end:
            break
        if i % step == 0:
            frames.append(frame[..., :3])
    reader.close()
    return frames, fps


def signature(alpha: np.ndarray) -> np.ndarray:
    """Silhouette fingerprint: the figure's mask cropped and resized to 24x48."""
    ys, xs = np.nonzero(alpha > 0.5)
    if ys.size == 0:
        return np.zeros((48, 24), np.float32)
    m = Image.fromarray(((alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0.5) * 255).astype(np.uint8))
    return np.asarray(m.resize((24, 48), Image.BILINEAR)).astype(np.float32) / 255


def main():
    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:
        k = argv.index("--")
        argv, passthrough = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("fighter")
    ap.add_argument("animation")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--end", type=float, help="seconds")
    ap.add_argument("--step", type=int, default=1, help="use every Nth video frame (speed)")
    ap.add_argument("--no-loop", action="store_true", help="don't look for a cycle; spread over the whole range")
    ap.add_argument("--min-cycle", type=float, default=0.4, help="shortest cycle to accept, in seconds")
    ap.add_argument("--bg", help="background colour, default auto")
    ap.add_argument("--tolerance", type=float, default=0.25)
    args = ap.parse_args(argv)

    folder = find_fighter(args.fighter)
    raw_frames, fps = read_frames(args.video, args.start, args.end, args.step)
    if len(raw_frames) < args.frames:
        sys.exit(f"only {len(raw_frames)} video frames in that range")
    print(f"read {len(raw_frames)} frames ({fps:.1f} fps video)")
    keyed, sigs = [], []
    bg = parse_color(args.bg) if args.bg else None
    for fr in raw_frames:
        a = np.concatenate([fr.astype(np.float32) / 255, np.ones(fr.shape[:2] + (1,), np.float32)], -1)
        k, used_bg = remove_background(a, bg, args.tolerance)
        bg = bg if bg is not None else used_bg  # detect once, reuse: same backdrop in every frame
        k[..., 3] = clean_specks(k[..., 3])
        keyed.append(k)
        sigs.append(signature(k[..., 3]))

    n = len(keyed)
    first, last = 0, n
    if not args.no_loop:
        min_gap = max(2, int(args.min_cycle * fps / args.step))
        best = None
        for i in range(n):
            for j in range(i + min_gap, n):
                d = float(np.abs(sigs[i] - sigs[j]).mean())
                if best is None or d < best[0]:
                    best = (d, i, j)
        if best is None:
            sys.exit("clip too short to find a cycle - use --no-loop or a lower --min-cycle")
        d, first, last = best
        print(f"cycle: frames {first}-{last} ({(last - first) * args.step / fps:.2f}s), "
              f"loop seam difference {d:.3f}" + ("  (high: the clip may not loop cleanly)" if d > 0.08 else ""))
    picks = [first + round(i * (last - first) / args.frames) for i in range(args.frames)]

    # lay the picked frames out as a sheet on green, with gaps, for the normal importer
    crops = []
    for p in picks:
        k = keyed[p]
        ys, xs = np.nonzero(k[..., 3] > 0.5)
        crops.append(k[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    gap = max(c.shape[1] for c in crops) // 3
    H = max(c.shape[0] for c in crops) + 2 * gap
    W = sum(c.shape[1] for c in crops) + gap * (len(crops) + 1)
    sheet = np.zeros((H, W, 3), np.float32)
    sheet[:] = (0, 1, 0)
    x = gap
    for c in crops:
        y = H - gap - c.shape[0]  # feet on a common baseline
        a = c[..., 3:4]
        sheet[y:y + c.shape[0], x:x + c.shape[1]] = c[..., :3] * a + sheet[y:y + c.shape[0], x:x + c.shape[1]] * (1 - a)
        x += c.shape[1] + gap
    out = ROOT / "raw" / "video" / f"{args.fighter}_{args.animation}_sheet.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((sheet * 255 + 0.5).astype(np.uint8)).save(out)
    print(f"picked video frames {picks} -> {out.relative_to(ROOT)}")

    cmd = [sys.executable, str(ROOT / "tools" / "import_sprites.py"), str(out), args.fighter, args.animation,
           "--frames", str(args.frames), *passthrough]
    env = dict(os.environ, BRAWLER_REBUILD="1")  # this video step is the recipe, not the inner import
    r = subprocess.run(cmd, cwd=ROOT, env=env)
    if r.returncode:
        sys.exit(r.returncode)
    recipes.record(folder, "import_video", args.animation, sys.argv[1:])


if __name__ == "__main__":
    main()
