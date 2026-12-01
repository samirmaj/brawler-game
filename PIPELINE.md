# Production pipeline: from Flow art to finished 16-bit sprites

This is the standard every sprite, effect and background in the game has to
meet, and the steps that get it there. The tools enforce most of it
automatically; the rest is a short hand pass.

```
STYLE BIBLE   the fixed rules below (resolution, sizes, palette, outline)
     |
REFERENCE     approved idle sprite per character: the ruler for size and pixel size
     |
MOVE BIBLE    per animation: keyframes, ms per frame, hit frames, expression, prompt
     |
GENERATE      Flow at 2k on a pose board, 1-4 poses per image, 4 takes, cherry-pick
     |
IMPORT        one recorded recipe per animation: key -> snap -> palette -> outline
     |        -> despeckle -> foot lock -> timing             (tools/import_sprites.py)
EXPRESSIONS   faces from the character's expression library stamped onto frames
     |
QA GATE       audit report -> onion-skin flip-through -> hand pass -> approve
```

---

## 1. Style bible (the fixed rules)

| Rule | Standard |
|---|---|
| Native resolution | **640×360**, shown at whole-number scales only (2x = 720p, 3x = 1080p), black bars if the window doesn't fit. Set in `content/game.json` `"resolution"`. Nano draws faces at half its body pixel size, so sprites are stored at that finer grid (`--native --detail 2`): body pixels are 2×2 blocks, face lines stay 1 px. |
| Character height | standing guard ≈ **137 px**, 38% of the screen height like the mockups (Ally v2 137 via `--size 0.9`, slugger 137, brawler 142, brute 161). Below ~0.85 the eyes start to lose their shape. Heads must read the same size across a character's animations. |
| Frame | 216×216, feet anchor (108,208). Long-reach characters 240×216 (Ally), anchor (120,208). |
| Pixels | Every pixel fully on or off. No anti-aliasing, no half-transparency, no blur. |
| Palette | Locked per character in `palette.json` (≤48 colours, created from the idle). Every frame uses only those colours. The palette is chosen so **every material gets shades**, not just the big areas: an earlier version picked colours by pixel count, gave Ally's face a single skin tone and turned it grey and featureless. Mapping is **family-locked**: a pixel only takes a palette colour of its own colour family (grey, blue, warm, dark; borderline pixels may pick either side). Plain nearest-colour mapping put jeans blue into the hood and hair brown into the greys; locking cut the stray pixels from ~0.6% to ~0.4%. |
| Outline | Every silhouette edge pixel is dark; the outline colour is the darkest palette colour. No light halo pixels. |
| Facing | Sprites face **right**. The engine mirrors them. |
| View | Three-quarter view, the same as the idle. Mixed side/front views flicker in motion. |
| Effects & HUD | Drawn on the same grid; no smooth vector shapes. |
| Backgrounds | Same grid (216 px tall layers), ≤48 colours per layer, darker and less saturated than the fighters, walkable floor matching the stage's `floor` band, no characters in them. |

## 2. Move bible

For every animation: a fixed number of keyframes with a name and a pose, a
duration per frame, which frames hit, and which expression the face shows.
Prompt lines go into the generation template (section 3).

**Timing rule of thumb:** wind-up short (40–60 ms), impact held (100–120 ms),
recovery medium (60–100 ms). Loops use even timing.

### Player (Ally)

| Animation | Keyframes (pose → prompt line) | ms per frame | Hits | Expression | Align |
|---|---|---|---|---|---|
| idle | 1 guard · 2 guard, chest slightly lifted | loop ~900 each + breathe | – | neutral / focused | feet |
| walk | 1 stride (right foot forward) · 2 passing, left knee lifted · 3 stride (left foot forward) · 4 passing, right knee lifted | 125 each | – | focused | feet |
| jab | 1 guard · 2 lead arm fully extended at shoulder height · 3 hold · 4 guard | 50 · 80 · 70 · 60 | 2–3 | fierce on 2–3 | back |
| knockout | 1 ready / wind-up (fist cocked by the ear) · 2 lunge · 3 power pose, body twisted into the punch · 4 hold · 5 follow-through | 50 · 60 · 110 · 110 · 100 | 2–4 | variants: neutral / smile / fierce | back |
| jump | 1 knees tucked, fists up | held | – | focused | head |
| jump kick | 1 knee chambered · 2 leg fully extended · 3 hold until landing | 80 · 120 · 120 | 2–3 | **fierce** (next to add) | head |
| dodge | 1 ducked low behind raised fists | held | – | focused | feet |
| intro | 1 front view, standing relaxed | held | – | confident | feet |
| run (later) | 6 frames: contact, down, passing, up × 2 legs | 80 each | – | focused | feet |

### Enemies (each)

| Animation | Keyframes | ms per frame | Notes |
|---|---|---|---|
| idle | 1 guard · 2 chest lifted | loop | |
| walk | 4: stride / passing / stride / passing | 125–140 | legs clearly different per frame |
| attack | 1 wind-up (readable!) · 2 strike · 3 recover | 150 · 90 · 120 | wind-up is the player's warning |
| hurt | 1 head snapped back · 2 doubled over | 120 each | |
| knockdown | 1 falling back at 45° · 2 almost horizontal · 3 lying flat | 80 · 80 · held | lying pose needs a wide frame |
| get-up | 1 propped on an elbow · 2 kneeling · 3 rising | 120 each | |

## 3. Generating art in Flow

1. **Make a pose board** with the character's approved idle in cell 1:
   `python tools/make_pose_board.py hero 4` → `raw/boards/hero_4poses.png`.
   Attach it to the Flow prompt as a reference image.
2. **Prompt template:**
   > @Name sprite sheet, three-quarter view, full body, character facing right,
   > use the attached image as the layout: pose 1 is the reference, draw the other
   > poses in the empty cells at exactly the same size and pixel size, standing on
   > the faint ground lines, clear empty space between poses. Poses: [one line per
   > keyframe from the move bible]. Flat solid pure green background (#00FF00), no
   > shadows, no text, no ground, no grid lines, 16-bit pixel art style.
3. **Rules:**
   - Always download at 2k. Measured on Ally's sheets: same art-pixel count as 1k (it is an upscale), but ~40% less JPEG noise inside each art pixel. Converting JPG to PNG afterwards changes nothing.
   - Green background measured: 95% fewer outline fixes than white (9 vs 180 on the same walk), shadows and gaps between legs removed exactly, white soles and the grey hood untouched.
   - Use pure green, or magenta (#FF00FF, `make_pose_board.py --bg "#ff00ff"`) for green outfits. Never grey: grey is too close to skin.
   - Ask for 1–4 poses per image and make 4 takes. Pick the best take per keyframe and combine them with `--add`/`--order`.
   - Describe the body's shape and where limbs are, not the technique or an opponent ("fist ends in front of her chin, elbow bent", not "uppercut"). No "away from a punch": the model can't show distance.
4. **Expressions:** one expression sheet per character, 4–6 head-and-shoulders close-ups in a row (neutral, focused, fierce, shout, smile, pain), imported into the expression library (section 5).
5. **More frames (in-betweens):** once the key poses of an animation are good, make a board
   with an empty cell between every two keys, showing both neighbours as outlines:
   `python tools/make_inbetween_board.py raw/ally-art/ally-walk01.png --order 1,2,3,6 --name ally_walk`
   → `raw/boards/ally_walk_inbetween.png` plus a ready prompt (`..._prompt.txt`). Codex then draws
   the halfway poses: a 4-key walk becomes 8 frames.
6. **Loops (walk, run, idle):** try a short Veo clip of the character walking in place on green, then `tools/import_video.py`. Video keeps the character consistent between frames.

**Colour versions.** Every regeneration drifts in colour (a "lighter skin" prompt also whitened Ally's hood and shirt). Record each new sheet:
`python tools/color_versions.py ally_v2 raw/ally_v2/<sheet>.jpg --label "what was asked"`. It stores dark/mid/light shades of skin, hair, hood, shirt, jacket, jeans, shoes and soles in the character's `color_versions.json` and draws `art_guides/<fighter>/color_versions.png` to compare versions.

## 4. Importing (recorded, repeatable)

```powershell
python tools/import_sprites.py raw/<sheet>.png <fighter> <animation> [options]
```

Pixel mode is the default. Each pose is snapped to its true pixel grid, mapped
onto the locked palette, given a dark outline, despeckled and aligned. Every
run is recorded in the fighter's `recipes.json`, and
`python tools/rebuild_art.py <fighter>` (or `--all`) rebuilds everything from
the raw sheets.

| Option | Use |
|---|---|
| `--order 1,4,5,7` | pick and order poses (repeats allowed) |
| `--add other.png` | take poses from more sheets too (numbered after the first) |
| `--native --detail 2` | the standard for Nano art: one exact pixel size per sheet, sampled at half size so the fine face lines survive. Ground shadows are removed (`--no-shadow` keeps them) |
| `--size 0.9` | with `--native`: smaller/bigger by sampling the ORIGINAL art with bigger/smaller cells, never by resizing finished pixels |
| `--native` | **no resizing**: every pose keeps its true pixel size. Use it whenever the art is already at game size (Nano sheets of the redesigned Ally: ~75 px). Any resize smears 1-pixel eyes and mouths |
| `--height 100` | size of the tallest pose; idle/walk scale every pose to it |
| `--ref-pose 1 --ref-by head` | mixed sheets: scale each sheet so its pose 1's head matches the idle |
| `--match-head 2` | crouches, jumps, raised arms: match pose 2's head to the idle |
| `--align back` | attacks: the back foot stays where it is in the idle (no sliding) |
| `--align head` | mid-air animations |
| `--durations 50,80,70,60` | ms per frame |
| `--pixel-size 10` | known source pixel size (art made from a pose board); default detects it |
| `--extend-palette 4` | this sheet adds a material the palette doesn't have yet |
| `--dry-run` | preview only (`art_guides/<fighter>/<animation>_import.png`) |

Also: `import_portrait.py` (HUD face), `auto_hitbox.py <fighter> --hurtbox` and
`auto_hitbox.py <fighter> <move>` (boxes fitted to the art), `patch_frame.py`
(swap a face or part from another frame or picture).

## 5. Expressions

**Lesson learned:** at 100 px tall, a face is only about 10×12 pixels. Shrinking
a big close-up portrait 8x averages the brows and mouth away, so "fierce"
comes out *blander* than the original (tested on Ally's jab and jump kick, then
reverted). At this scale an expression is a few deliberate pixels: angled brow
pixels, a mouth line, teeth. So expressions must be **drawn at sprite size**:

- **Best:** an expression sheet of *heads at the sprite's pixel size*. Use a pose
  board whose cell 1 is the idle sprite (`make_pose_board.py hero 5`) and ask for
  "head and shoulders only, same pixel size as the reference, exaggerated
  expressions: angry brows, gritted teeth, wide grin…". Import with
  `--pixel-size 10` so the grid is exact.
- **Or by hand:** in the viewer's pixel editor (E), 3–6 pixels per expression,
  painted once per face and then copied across frames with `patch_frame.py --from`.

`python tools/import_expressions.py raw/<sheet>.png hero --names neutral,fierce,smile,shout`
stores each face in `content/characters/hero/expressions/` at sprite size. Then:

```powershell
python tools/patch_frame.py hero jump_kick --expression fierce --to 2 3
```

This stamps the face onto those frames (head found automatically, palette and
outline kept). It's recorded in the recipe like every other step. For random
variety on a move, use `"variants"` in `fighter.json`.

### Faces: pick the best one, swap parts

Generated frames don't all get the face right: an eye can come out as a dark blob,
a mouth a pixel off. Instead of living with it:

1. `python tools/face_gallery.py ally_v2` → `art_guides/ally_v2/face_gallery.png`: every
   frame's face side by side, labelled `animation:frame`, with an eye-white count (low =
   an eye came out as a blob). Pick the best face for the head angle you need.
2. The face parts are marked once on a reference frame in the fighter's `face_parts.json`
   (`face`, `eyes`, `nose`, `mouth` as x,y,w,h).
3. Swap a part from any frame of any animation:
   `python tools/patch_frame.py ally_v2 idle --from walk:3 --part face --to 1 2 3 4 5 6 --follow-head`
   `--part eyes` (or `nose`, `mouth`) swaps only that part. `--follow-head` moves the part
   exactly with the head, so the face keeps the head's rhythm while hair keeps its own motion.
   Without it the part goes wherever that frame's own face is.

Every swap is a recorded step and is repeated on rebuild.

**Study what works:** `python tools/motion_reference.py ally_v2 punch` writes a frame sheet,
an outline overlay of all frames, a movement table (head and fists) and a GIF.

## 6. Quality gate (definition of done)

An animation is **done** when:

1. `python tools/audit_sprites.py <fighter> <animation>` shows **no FAIL**. WARNs
   are looked at in `art_guides/<fighter>/audit_<animation>.png` (magenta =
   off-palette, red = specks/clipped, cyan = halo, yellow = lone pixels).
   A "scale" warning on frames where a fist is next to or above the head is a
   known false alarm.
2. **Faces:** open `art_guides/<fighter>/<animation>_faces.png`, written by every
   import. The top row is the snapped head and the bottom row the finished one;
   they must look the same (skin tones, eyes, mouth). Automatic checks can't
   judge a 10-pixel face reliably, so this is a human look, and it takes seconds.
3. In the viewer (`python tools/viewer.py <fighter>`), the animation is played,
   then stepped through with **onion skin (O)**: feet, hips and head stay put
   where they should.
4. **Flicker:** press **C** in the viewer. Red pixels changed since the previous frame
   although that body part didn't move (a hair strand flipping, a fold appearing):
   Nano redrawing details differently per frame. Real motion isn't marked. Decide per
   spot: keep it, copy it from the previous frame (**V** brush in edit mode, or **K**
   for all red pixels of the frame), or repaint it. The audit counts it too (orange).
5. The hand pass is done in pixel edit mode (**E**: paint / erase / blend / copy): faces,
   hands, seams and flicker. **Hand edits are never lost:** every import keeps its
   untouched result in `_import/`, the difference to your edited PNG is stored in
   `edits/<animation>.png` and painted back on after every re-import or rebuild. This
   covers the viewer, nudges and edits made in other art programs.
6. It's approved with **A** in the viewer (or `audit_sprites.py --approve`).
   Every re-import resets it to draft. With **F1** in the game, unapproved or
   stand-in animations are labelled.

## 7. Changing resolution

`python tools/rescale_content.py <w> <h>` rescales every pixel value in
`content/`, then `python tools/rebuild_art.py --all` rebuilds all sprites from
their raw sheets. Earlier versions are kept in `backups/content_640x360/` (first pipeline) and `backups/content_384x216/`.

## Off-colour rules (color_rules.json)

Stray colours inside a material (light blue in the hoodie, brown in the hood) are fixed by rules, not by hand per frame.
`python tools/color_rules.py <fighter> init` guesses which palette colours belong to which material (chart: `art_guides/<f>/materials.png`); correct the lists in `content/characters/<f>/color_rules.json` if needed.
`python tools/color_rules.py <fighter> report` lists every case ("colour X inside material Y", with counts and zoomed examples in `offcolor_report.png`) under `"found"` with `"to": null`. Set `to` to a colour, `"nearest"` (closest shade of that material) or `"keep"`, run report again (decided cases move to `"rules"`), then `rebuild_art.py`.
Rules are applied wherever an import copy is saved (import, patch_frame, lock_region), so every rebuild and every future sheet is cleaned the same way. Hand edits sit on top and are not changed. Pixels on the silhouette edge and dark line colours (outlines, seams) are left out; `report --lines` lists the dark ones separately.

## Hand painting in Aseprite (tools/aseprite_bridge.py)

Hand cleanup is done in Aseprite, on the practice copy:

    python tools/aseprite_bridge.py open ally_edit idle     # writes aseprite/idle.aseprite, launches Aseprite
    (paint, Ctrl+S in Aseprite)
    python tools/aseprite_bridge.py save ally_edit idle     # back into the game as hand edits
    python tools/promote_edits.py ally_edit ally_v2 idle    # to the real fighter when happy

The file is indexed with the locked palette ordered by material ramps (entries named "hoodie 3/6", for shading ink). It has a `sprite` layer, a `still (linked)` layer when the bottom of every frame is identical (edit once, all frames change), and a hidden `reference (not exported)` layer with the import before any hand edits. On save, visible layers are flattened (never layers whose name starts with "ref"), the PNG is written, the edit layer records the changes, and changed frame durations go into fighter.json. Don't resize the canvas. Added or removed frames can't be hand edits: `save ... --as NEW` keeps them as a new animation. Aseprite's own path: set the `ASEPRITE` environment variable if it isn't found.

## Scorecard: how well a sprite captures its reference (tools/sprite_score.py)

    python tools/sprite_score.py ally_v2 idle --also ally_edit --names "current" "edited"

Analyses the reference sheet from the import recipe at full resolution (materials from color_rules.json, per-material tone levels learned from the reference, thin dark lines as 1-px centre lines; picture: `art_guides/<f>/reference_<anim>.png`), registers every sprite frame onto its pose and scores it. Match: silhouette, material, tone (areas only), line recall and precision. Quality: line width (1.00 = every line 1 px), doubled corners, stray colours, single-pixel tone specks, flicker. `score_<anim>.png` shows the table plus a diagnostic row per version (red wrong material, orange wrong tone, cyan missed line, magenta extra line, yellow speck). Any change to the import should be judged with it: match must not drop while quality improves. Baseline (idle, Dec 2026): line width 2.28, doubled corners 24/100, tone match 81%, material match 91%.

### Refined import, phase 2: fill by material and tone (tools/refine_import.py)

`python tools/refine_import.py ally_v2 idle` re-colours the area pixels of the current import from the reference analysis (majority material and tone in each pixel's footprint; only pixels whose material or tone disagrees change, so deliberate hue variety like the jacket's highlights stays). Geometry, lines and the patched face are kept. Output: `content/characters/<f>/_lab/<anim>_fill.png` (not in git, nothing in the fighter changes). Idle result: tone match 81% -> 91%, stray colours 10.8 -> 8.2 /1000 px, specks 27.2 -> 25.6, about 600 px recoloured per frame. Line quality is unchanged: that's phase 3.

### Refined import, phase 3: 1-px lines

`refine_import.py` also writes `_lab/<anim>_lines.png`: the silhouette gets a 1-px outline (corner pixels of L-steps removed so it steps diagonally, always a truly dark colour from the reference's own edge), inner lines are drawn 1 px wide from the reference's centre lines (pixel-perfect), and the doubled half of today's thick lines next to them becomes area colour. Dark materials (jacket, gloves) are not thinned: their rim is shading. Idle: line width 2.27 -> 2.00 (the jacket and the patched face keep theirs), flicker 36 -> 27, material/tone match unchanged. The scorecard's corner count now counts only real L-corners in 1-px lines (they were rare: under 1 per 100 line px).

### Native grid (Dec 2026 finding)

Codex draws pixel art on its own grid (~5.7 source px per pixel, the idle pose is 42x79 of those). Today's import samples it at 2.22 sprite px per Codex px (detail 2 x size 0.9): not a whole number, so every Codex pixel becomes 2 or 3 sprite pixels and clean staircase lines turn into uneven blocks (34.8% uneven outline steps). Sampling on the reference's own grid (middle of each cell, most common palette colour; `refine_import.native_sheets`) gives the reference's bold lines and regular steps back (9.7% uneven steps, line recall 99.8%); shown at exact 2x it is 158 px tall. The silhouette is closed with a dark outline, and the face can take half-cell detail nested in the 2x2 blocks. Output: `_lab/idle_native1x.png`, `_lab/idle_native2x.png`. Phases 2/3 (re-colouring / thinning at 2.22x) didn't remove the noise and are superseded by this direction. Note: quality numbers depend on scale; score 2x versions at their native size.

### Native x2: stabilize + leg lock (lab)

`refine_import.native_stable(folder, "idle", lock_below=75)` places the native poses in half-size frames (feet on the half anchor), runs stabilize (loop) and the leg lock on the native grid, then doubles to 2x (`_lab/idle_native2x_stable.png`). The scorecard now scores "@2" versions at native size, so specks and steps aren't hidden in 2x2 blocks. Idle: flicker 22 -> 13 native px per frame, legs identical in every frame; spatial noise is unchanged (56 single-pixel tone dots per 1000 native px: Codex's own texture) and is the next step, together with the face.

### Native x2: despeckle (lab)

`refine_import.native_despeckle` removes single-pixel tone dots on the native grid: a pixel whose tone level (material + shadow/base/highlight) none of its 8 neighbours shares takes the level (and most common colour) that at least 3 of 8 neighbours share. Kept: silhouette outline, dark pixels connected to other dark pixels (lines), the jacket (leather highlights) and the face (top 40% skin). Chain: despeckle -> stabilize -> leg lock -> despeckle again (stabilize can copy dots back) -> 2x. `native_stable(folder, "idle", lock_below=75, despeckle=True, min_share=3, final=True)` -> `_lab/idle_native2x_clean_b.png`. Idle: tone dots 56.5 -> 38.7 per 1000 native px, all match scores unchanged.
Also in the native chain: (1) inside the hoodie the two cool greys #76767f and #858e9a (read as jeans blue next to the warm hood greys) become the nearest warm hoodie shade, with the material decided from a 7x7 window so clusters next to the outline are caught (`LAB_RULES`, lab-only until native replaces the current import; color_rules.apply_rules' 6-of-8 context missed them). (2) 1-px straight lines with nothing on either side are dropped from each native pose: a faint cell-divider line of the Codex sheet survived keying in poses 2, 3, 5 and 6. Fixing it raised silhouette match 95.6% -> 97.6% and line precision 93.2% -> 96.7%.

### Native x2: face (lab)

`refine_import.face_source(sheet, pose, mm)` samples a reference pose at 2x with its face (skin in the top 30% of the figure, grown by one native pixel) at half-cell detail; `paste_face(frame2x, src, mask, mm)` puts it on a frame, shifted in whole native pixels (so the 2x2 blocks stay on the grid) to best overlap the frame's face area, leaving the outline alone. Variant A uses each idle pose's own face (`_lab/idle_native2x_faceA.png`), variant B the walk's frame 3 face, as the current Ally does (`_lab/idle_native2x_faceB.png`). Neither has the hand-painted eye and smile of the current Ally yet. Known leftovers for the cleanup round: blue-grey at the bottom of the hood near the jacket, a skin-coloured pixel flickering at the top of the hood near the hair.

### Reference palette (decision test, lab)

`refine_import.reference_palette` builds a palette from the Codex sheets themselves: every cell of the reference grid (median of its middle, key spill removed), labelled by material, k-means per material (hoodie 4, hair 3, skin 4, jacket 5, jeans 4, shoes 3, soles 3) plus 2 outline shades for cells darker than 0.13 = 28 colours. `native_pose_ramps` maps each cell to the nearest shade of its own material, so no colour can cross materials. On the run and idle references this uses 25-26 colours instead of 46-48 and matches the reference's black jacket, warm hood and sole highlights far better than the old 48-colour palette (built from the 2.22 import). Ramps: `_lab/ramps.pkl`.

## Native import (Dec 2026): tools/import_native.py

Ally is rebuilt on the native grid in the practice fighter `ally_native` (the playable `ally_v2` stays until it's replaced). `import_native.py SHEET FIGHTER ANIM [--order] [--align] [--durations] [--once] [--stabilize loop|chain] [--lock-below ROW] [--face own]`: reference palette per material (palette.json + color_rules.json, built with `--build-palette`), native sampling, outline closed (diagonal corners too), sheet lines and slivers dropped, half-cell face, placement in half-size frames, despeckle, stabilize, leg lock, despeckle, x2, saved through the edit layer and recorded (rebuild_art reproduces it pixel for pixel). Size guard: head width 19-24 drawn px (every Ally sheet so far: 20-23, Codex and the old Nano poses sheet alike). Audit: no FAILs; the audit's flicker numbers run higher on 2x sprites (one changed drawn pixel = 4 px) - by frame_changes the native idle flickers less than ally_v2 in every region.

**Spikes on the knockout hood (fixed):** the knockout comes from a JPEG with a thin, soft hood outline. On the native grid that left a second, blended row of cells *outside* the real outline (only its dark ends showed: "horns") plus single outline cells sticking up. The old importer's spur cleanup (clean_frame) never made it into the native chain, and no audit check looked for attached spurs, so it went through. `native_pose_ramps` now removes fringe outside the outline (a non-outline cell with the outside on one side and the outline right behind it), dark spurs and diagonal-only cells until nothing changes; the audit has a new `spurs` FAIL (2x sprites judged on their drawn pixels). The current ally_v2 has small spurs too (1-8 px per animation) - less visible at its finer scale.
