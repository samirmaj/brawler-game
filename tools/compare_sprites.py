"""Compare an animation of two fighters (e.g. the real one and the practice copy) frame by frame.

    python tools/compare_sprites.py ally_v2 ally_edit idle

Writes to art_guides/<second fighter>/:
  <anim>_compare.html  interactive: side by side / A-B flip / changes overlay, play or step,
                       zoom; per-frame counts of recoloured, added and erased pixels
  <anim>_compare.png   static sheet: original, edited, changes (one column per frame)
Change colours: magenta = recoloured, green = added (was empty), cyan = erased.
"""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.settings import GUIDES  # noqa: E402
from import_sprites import find_fighter  # noqa: E402

BG = (60, 56, 74)
RECOL, ADDED, ERASED = (255, 0, 255), (60, 230, 90), (40, 220, 255)


def font(size):
    for f in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def load(fighter, anim):
    folder = find_fighter(fighter)
    raw = json.loads((folder / "fighter.json").read_text(encoding="utf-8"))
    a = raw["animations"][anim]
    fw = raw["frame_size"][0]
    s = np.asarray(Image.open(folder / a["file"]).convert("RGBA"))
    dur = a.get("durations") or [round(1000 / a.get("fps", 12))] * a["frames"]
    return folder, [s[:, i * fw:(i + 1) * fw] for i in range(a["frames"])], dur


def flat(f):
    al = f[..., 3:4] / 255.
    return (f[..., :3] * al + np.array(BG) * (1 - al)).astype(np.uint8)


def changes(a, b):
    sa, sb = a[..., 3] > 0, b[..., 3] > 0
    recol = sa & sb & (a[..., :3] != b[..., :3]).any(-1)
    return recol, ~sa & sb, sa & ~sb


def overlay(a, b):
    img = (flat(b) * 0.35 + np.array(BG) * 0.2).astype(np.uint8)
    recol, added, erased = changes(a, b)
    img[recol], img[added], img[erased] = RECOL, ADDED, ERASED
    return img


def png64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def offcolor_counts(folder_rules, frames):
    p = folder_rules / "color_rules.json"
    if not p.exists():
        return None
    import color_rules
    m = color_rules.Materials(json.loads(p.read_text(encoding="utf-8")))
    return [int(m.offcolor(f)[0].sum()) for f in frames]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original")
    ap.add_argument("edited")
    ap.add_argument("animation")
    ap.add_argument("--zoom", type=int, default=4, help="zoom of the static sheet")
    args = ap.parse_args()
    fo, A, dur = load(args.original, args.animation)
    fe, B, dur_b = load(args.edited, args.animation)
    if len(A) != len(B):
        sys.exit(f"{args.original} has {len(A)} frames, {args.edited} has {len(B)}")
    # crop to everything drawn in either version
    allm = np.any([f[..., 3] > 0 for f in A + B], axis=0)
    ys, xs = np.nonzero(allm)
    y0, y1, x0, x1 = max(0, ys.min() - 3), ys.max() + 4, max(0, xs.min() - 3), xs.max() + 4
    A = [f[y0:y1, x0:x1] for f in A]
    B = [f[y0:y1, x0:x1] for f in B]
    stats = []
    for a, b in zip(A, B):
        r, ad, er = changes(a, b)
        stats.append({"recoloured": int(r.sum()), "added": int(ad.sum()), "erased": int(er.sum())})
    rules_folder = fo
    off_a, off_b = offcolor_counts(rules_folder, A), offcolor_counts(rules_folder, B)

    out_dir = GUIDES / args.edited
    out_dir.mkdir(parents=True, exist_ok=True)

    # static sheet
    z = args.zoom
    h, w = A[0].shape[:2]
    f_big, f_s = font(20), font(15)
    top, gap, lab = 34, 8, 150
    W = lab + len(A) * (w * z + gap)
    H = top + 3 * (h * z + gap) + 30
    sheet = Image.new("RGB", (W, H), (28, 26, 36))
    d = ImageDraw.Draw(sheet)
    rows = [(args.original, [flat(a) for a in A]), (args.edited, [flat(b) for b in B]),
            ("changes", [overlay(a, b) for a, b in zip(A, B)])]
    for r, (name, imgs) in enumerate(rows):
        yy = top + r * (h * z + gap)
        d.text((10, yy + h * z // 2 - 10), name, fill=(255, 230, 120), font=f_big)
        for i, im in enumerate(imgs):
            xx = lab + i * (w * z + gap)
            sheet.paste(Image.fromarray(im).resize((w * z, h * z), Image.NEAREST), (xx, yy))
            if r == 0:
                d.text((xx + 4, 8), f"frame {i + 1}", fill=(230, 230, 240), font=f_big)
    for i, s in enumerate(stats):
        xx = lab + i * (w * z + gap)
        d.text((xx + 4, H - 26), f"{s['recoloured']} recol  {s['added']} add  {s['erased']} erase",
               fill=(200, 200, 220), font=f_s)
    png = out_dir / f"{args.animation}_compare.png"
    sheet.save(png)

    # interactive page
    data = {
        "names": [args.original, args.edited], "anim": args.animation, "w": int(w), "h": int(h),
        "dur": [int(v) for v in dur], "dur_b": [int(v) for v in dur_b],
        "a": [png64(flat(a)) for a in A], "b": [png64(flat(b)) for b in B],
        "c": [png64(overlay(a, b)) for a, b in zip(A, B)],
        "stats": stats, "off_a": off_a, "off_b": off_b,
    }
    html = PAGE.replace("__DATA__", json.dumps(data)).replace("__TITLE__",
                                                             f"{args.animation}: {args.original} vs {args.edited}")
    page = out_dir / f"{args.animation}_compare.html"
    page.write_text(html, encoding="utf-8")
    tot = {k: sum(s[k] for s in stats) for k in ("recoloured", "added", "erased")}
    print(f"changed: {tot['recoloured']} recoloured, {tot['added']} added, {tot['erased']} erased")
    for i, s in enumerate(stats, 1):
        print(f"  frame {i}: {s['recoloured']} recoloured, {s['added']} added, {s['erased']} erased")
    if off_a is not None:
        print(f"off-colour px (color_rules of {args.original}): {sum(off_a)} -> {sum(off_b)}")
    print("page: ", page)
    print("sheet:", png)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #1c1a24; color: #e6e4ee; font: 14px/1.4 system-ui, sans-serif; }
  header { padding: 14px 20px 6px; }
  h1 { font-size: 18px; margin: 0 0 4px; font-weight: 600; }
  .sub { color: #a9a5b8; }
  .bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 8px 20px; }
  .group { display: flex; border: 1px solid #3a3648; border-radius: 6px; overflow: hidden; }
  .group button { background: #262331; color: #e6e4ee; border: 0; padding: 6px 12px; cursor: pointer; font: inherit; }
  .group button + button { border-left: 1px solid #3a3648; }
  .group button.on { background: #4b3f78; }
  .bar label { color: #a9a5b8; margin-left: 8px; }
  main { display: flex; gap: 28px; padding: 10px 20px; flex-wrap: wrap; align-items: flex-start; }
  figure { margin: 0; }
  figcaption { color: #ffe67a; font-weight: 600; margin-bottom: 6px; }
  canvas { image-rendering: pixelated; background: #3c384a; border-radius: 4px; display: block; }
  .legend span { display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin: 0 4px -1px 12px; }
  table { border-collapse: collapse; margin: 6px 20px 24px; font-variant-numeric: tabular-nums; }
  th, td { padding: 4px 12px; text-align: right; border-bottom: 1px solid #2e2a3a; }
  th:first-child, td:first-child { text-align: left; color: #a9a5b8; }
  td.cur { background: #2f2a44; }
  .hint { color: #8d89a0; padding: 0 20px 6px; }
</style></head><body>
<header><h1 id="title"></h1><div class="sub" id="sub"></div></header>
<div class="bar">
  <div class="group" id="mode">
    <button data-m="side" class="on">Side by side</button>
    <button data-m="flip">A/B flip</button>
    <button data-m="changes">Changes</button>
  </div>
  <div class="group">
    <button id="prev" title="Left arrow">&#9664;</button>
    <button id="play" title="Space">Play</button>
    <button id="next" title="Right arrow">&#9654;</button>
  </div>
  <label>Zoom <input id="zoom" type="range" min="2" max="8" value="4"></label>
  <span class="legend" id="legend"><span style="background:#ff00ff"></span>recoloured<span style="background:#3ce65a"></span>added<span style="background:#28dcff"></span>erased</span>
</div>
<div class="hint" id="hint"></div>
<main id="view"></main>
<table id="stats"></table>
<script>
const D = __DATA__;
const n = D.a.length;
let frame = 0, mode = "side", playing = false, flipB = true, timer = null, zoom = 4;
const load = srcs => srcs.map(s => { const i = new Image(); i.src = s; return i; });
const IA = load(D.a), IB = load(D.b), IC = load(D.c);
document.getElementById("title").textContent = `${D.anim}: ${D.names[0]} vs ${D.names[1]}`;
const tot = k => D.stats.reduce((s, x) => s + x[k], 0);
document.getElementById("sub").textContent =
  `${tot("recoloured")} recoloured, ${tot("added")} added, ${tot("erased")} erased` +
  (D.off_a ? ` · off-colour pixels ${D.off_a.reduce((a, b) => a + b, 0)} → ${D.off_b.reduce((a, b) => a + b, 0)}` : "");

function panel(label, img) {
  const f = document.createElement("figure");
  const c = document.createElement("canvas");
  c.width = D.w * zoom; c.height = D.h * zoom;
  const g = c.getContext("2d"); g.imageSmoothingEnabled = false;
  const draw = () => { g.clearRect(0, 0, c.width, c.height); g.drawImage(img, 0, 0, c.width, c.height); };
  img.complete ? draw() : img.onload = draw;
  const cap = document.createElement("figcaption"); cap.textContent = label;
  f.append(cap, c); return f;
}
function render() {
  const v = document.getElementById("view"); v.replaceChildren();
  const fl = ` · frame ${frame + 1}/${n}`;
  if (mode === "side") { v.append(panel(D.names[0] + fl, IA[frame]), panel(D.names[1] + fl, IB[frame])); }
  else if (mode === "flip") { v.append(panel((flipB ? D.names[1] : D.names[0]) + fl, flipB ? IB[frame] : IA[frame])); }
  else { v.append(panel("changes" + fl, IC[frame]), panel(D.names[1] + fl, IB[frame])); }
  document.getElementById("legend").style.visibility = mode === "changes" ? "visible" : "hidden";
  document.getElementById("hint").textContent = mode === "flip"
    ? "A/B flip: switches between the two every 400 ms while paused, so differences jump out. ← → step frames, Space plays."
    : "← → step frames · Space plays at the animation's own timing.";
  stats();
}
function stats() {
  const t = document.getElementById("stats");
  const head = "<tr><th></th>" + D.stats.map((_, i) => `<th>frame ${i + 1}</th>`).join("") + "</tr>";
  const row = (name, vals) => `<tr><td>${name}</td>` + vals.map((x, i) =>
    `<td class="${i === frame ? "cur" : ""}">${x}</td>`).join("") + "</tr>";
  let h = head + row("recoloured", D.stats.map(s => s.recoloured)) + row("added", D.stats.map(s => s.added)) +
    row("erased", D.stats.map(s => s.erased));
  if (D.off_a) h += row("off-colour before", D.off_a) + row("off-colour after", D.off_b);
  h += row("duration ms", D.dur_b.map((x, i) => x === D.dur[i] ? x : `${D.dur[i]} → ${x}`));
  t.innerHTML = h;
}
function step(d) { frame = (frame + d + n) % n; render(); }
function tick() {
  if (playing) { step(1); timer = setTimeout(tick, D.dur_b[frame]); }
  else if (mode === "flip") { flipB = !flipB; render(); timer = setTimeout(tick, 400); }
}
function restart() { clearTimeout(timer); timer = null; if (playing || mode === "flip") timer = setTimeout(tick, playing ? D.dur_b[frame] : 400); }
document.querySelectorAll("#mode button").forEach(b => b.onclick = () => {
  document.querySelectorAll("#mode button").forEach(x => x.classList.toggle("on", x === b));
  mode = b.dataset.m; flipB = true; render(); restart();
});
document.getElementById("prev").onclick = () => step(-1);
document.getElementById("next").onclick = () => step(1);
const playBtn = document.getElementById("play");
playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; restart(); };
document.getElementById("zoom").oninput = e => { zoom = +e.target.value; render(); };
document.addEventListener("keydown", e => {
  if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "ArrowRight") step(1);
  else if (e.key === " ") { e.preventDefault(); playBtn.click(); }
});
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
