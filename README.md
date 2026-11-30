# STREET FIST: a data-driven 2D beat 'em up

A small Python/pygame engine for side-scrolling brawlers. **The code is the
engine and the game is data.** Characters, moves, enemies, stages, effects and
the HUD are JSON files plus PNGs in `content/`. Adding content normally means
making art, importing it with a tool, and editing a bit of JSON. No Python changes needed.

```powershell
pip install -r requirements.txt
python main.py
```

| Action | Keyboard | Gamepad |
|---|---|---|
| Move (including depth up/down) | Arrows / WASD | Stick / D-pad |
| Attack | J or Z | X (button 2) |
| Jump | K, X or Space | A (button 0) |
| Special (not used yet) | L or C | Y (button 3) |
| Debug: show hitboxes and floor | F1 | |
| **Reload all content without restarting** | **F5** | |
| Fullscreen / Pause / Back | F11 / P / Esc | |

Combos: press Attack, then press Attack again while the jab connects to throw
the knockout punch. Jump, then Attack, does a jump kick.

> **Making art? Start with [PIPELINE.md](PIPELINE.md).** It has the art
> standard (resolution, sizes, palette, outline), the move bible (keyframes and
> timing per animation), Flow prompt rules, and the quality gate every sprite
> passes. The sections below are the reference for individual tools.

---

## Folder layout

```
brawler/
  main.py                  start the game
  engine/                  the engine (you rarely need to touch this)
  content/                 the game itself
    game.json              title, player character, stage order, controls, effects, HUD settings
    characters/hero/       fighter.json + one PNG strip per animation (+ portrait.png)
    enemies/brawler/       same format + an "ai" block (also slugger, brute)
      palette.json         the fighter's locked colours
      recipes.json         every recorded art step, replayed by rebuild_art.py
      expressions/         the fighter's expression library (faces at sprite size)
    stages/street/         stage.json + background layer PNGs
    effects/               hit.png, hit_big.png, dust.png (sprite strips)
    ui/                    portrait_frame.png, bar_frame.png, go.png (+ optional font)
    sfx/                   hit.wav, whoosh.wav, jump.wav, land.wav, ko.wav
  tools/
    import_sprites.py      raw AI / hand-drawn sheet -> clean pixel-art strip   <- the main art tool
    import_video.py        video clip (e.g. Veo walk cycle) -> animation
    import_expressions.py  close-up faces -> expression library
    import_layer.py        background / foreground prop -> stage layer
    import_portrait.py     face picture -> HUD portrait
    make_pose_board.py     layout reference image for Flow (with the character's sprite in cell 1)
    audit_sprites.py       quality audit + approval
    rebuild_art.py         rebuild a fighter's art from its recipes
    viewer.py              viewer, hitbox editor, onion skin, pixel editor (auto-reloads)
    patch_frame.py         swap a face or part between frames / from a picture / from the expression library
    auto_hitbox.py         fit hitboxes and hurtboxes to the art
    clean_sprite.py        remove stray specks
    rescale_content.py     change the native resolution
    new_fighter.py         scaffold a new character / enemy
    make_placeholders.py   generate any missing art
  art_guides/              import previews, audit images, hitbox reference strips
  raw/                     the source sheets from Flow (keep them: recipes rebuild from them)
  raw/boards/              pose boards made by make_pose_board.py
  backups/content_640x360/ the game before the switch to 384x216
```

The game renders at **384x216** (set in `content/game.json`) and scales up with
crisp pixels. Characters are about **100 px tall** in **128x128** frames
(Ally 144x128), with the feet at **(64, 124)**. All art is real pixel art on that
grid; see [PIPELINE.md](PIPELINE.md).

---

## The art workflow with Google Flow (or any AI / drawing tool)

```
 Flow image  -->  tools/import_sprites.py  -->  tools/viewer.py  -->  F5 in game
 (raw sheet)      removes bg, finds poses,      check timing, drag     play it
                  scales, aligns the feet       hitboxes, nudge frames
```

### 1. Generate the sheet

Put each animation in its own image. Include these rules in every prompt,
because they are what the importer relies on:

> *side view, full body, [character] facing right, [N] poses of a [walk cycle / punch / …]
> animation in one horizontal row, evenly spaced with clear empty space between poses,
> same size and same ground line in every pose, flat solid pure green background (#00FF00),
> no shadows, no text, no floor, 16-bit pixel art style*

* **Background:** use pure green. If the character wears a lot of green,
  use magenta (#FF00FF) instead.
* **Separation:** poses must not touch or overlap. If they do, use `--grid` (see below).
* **No shadows or ground**, otherwise the shadow gets treated as part of the character.
* **Frame counts that work well:** idle 4, walk 6, punch 3–4, kick 4–5, jump 2,
  jump kick 3, hurt 2, knockdown 3, get up 3. A few strong poses beat a long wobbly cycle.

### 2. Import it

```powershell
python tools/import_sprites.py raw/hero_idle.png hero idle --frames 4 --height 150
python tools/import_sprites.py raw/hero_walk.png hero walk --frames 6
python tools/import_sprites.py raw/hero_punch.png hero punch --frames 4 --colors 48
```

For each import, the tool:
- removes the background and cleans colored fringes off the edges
- finds the poses and drops stray specks or watermarks
- scales and aligns every pose so the feet stand on the anchor
- writes `content/characters/hero/<anim>.png`, keeping the old file in `_backup/`
- updates `fighter.json`
- saves a **preview** to `art_guides/hero/<anim>_import.png` so you can check what it detected

Useful options:

| option | when to use it |
|---|---|
| `--frames N` | Always. It warns you if a different number of poses was found. |
| `--height 150` | Sets the character's height in game pixels. Importing idle/walk remembers it for later sheets. |
| `--match-head 2` | **Best for anything that isn't standing upright** (crouches, jumps, raised arms): scales the sheet so pose 2's head is the same size as in the idle. Pick a pose where the head is clearly visible (not covered by fists). |
| `--align head` | For mid-air animations (jump, flying kick): keeps the head steady between frames instead of the lowest foot. |
| `--scale 0.3` | Exact scale, if `--match-head` gets confused (for example by a fist next to the head). |
| `--grid 6x1` | Poses touch each other: cut the image into 6 equal cells instead. |
| `--order 1,2,3,2` | Reorder or reuse poses, here to get a ping-pong idle. |
| `--colors 48` | Reduces the palette for a crisper, more "real" pixel-art look. |
| `--no-normalize` | Idle and walk make every pose the same height by default. This turns that off. |
| `--grow` | A pose (wide kick, lying down) doesn't fit in the frame: enlarges all frames. |
| `--align center` | Center on the body instead of the feet. |
| `--bg "#ff00ff" --tolerance 0.3` | Background wasn't detected well. |
| `--shrink 2` | The art has a light or colored halo around its outline: trims that many source pixels off the edge. For a 2k source use about `--shrink 3`. |
| `--filter lanczos` | Sharper downscaling that keeps small details like eyes from blurring shut. Works best with high-resolution (2k) renders. |

**Tip: render sheets at 2k when Flow offers it.** The extra resolution gives cleaner, more detailed sprites after scaling down, especially faces and eyes.
| `--dry-run` | Only writes the preview. Nothing in the game changes. |
| `--fps 12`, `--once`, `--loop` | Playback speed and looping. |

### 3. Check and fix in the viewer

```powershell
python tools/viewer.py hero
```

| key / mouse | does |
|---|---|
| Up / Down, Left / Right, Space | pick animation, step frames, play/pause |
| **Drag with the mouse** | draw the selected box (saved immediately) |
| **Tab** | choose which box: the hurtbox, or the hitbox of a move on this animation |
| **[** and **]** | set the move's first and last *active* frame (when it can hit) |
| **Shift + arrows** | nudge the current frame 1 px, for a frame that wobbles |
| F / G / H / + - | flip, grid, show boxes, zoom |

* **Blue (hurtbox)** is where this fighter can be hit. One box per fighter.
* **Red (hitbox)** is where a move hits, and only counts on its active frames
  (marked red under the thumbnails).

The viewer reloads every time a file changes, so you can keep it open while you import.

**Pixel editing (cleanup):** in the viewer, press **E** for pixel edit mode.
Left mouse paints, right mouse picks a colour from the sprite, **P / X / B**
switch between paint, erase and blend, **1–3** set the brush size, and
**Ctrl+Z** undoes. Mouse wheel zooms, and middle-drag pans. **Blend** averages a
pixel with its neighbours, which is the quickest way to soften a hard seam such
as a ruler-straight shading line through a face. Every stroke is saved
immediately, and the first change to a file backs it up to `_backup/`. For big
repaints, use Aseprite or LibreSprite on the PNG: the viewer reloads when you save.

**Removing stray specks automatically:**

```powershell
python tools/clean_sprite.py brute            # every animation; --dry-run to only report
```

**Fixing one bad part of a frame** (a blurry face, a mangled hand): copy that
region from a good frame of the same animation. It's auto-aligned to the pixel,
and you can check it with `--dry-run` first (preview in `art_guides/`):

```powershell
python tools/patch_frame.py hero idle --from 1 --to 2 --region 70,33,52,44
```

`--region` is x,y,w,h inside one frame, or `auto` (the default) to find the head
in each frame automatically.

**Fitting a hitbox automatically:** anything in the active frames that sticks
out of the body (the fist, the boot) becomes the hitbox:

```powershell
python tools/auto_hitbox.py hero punch_finisher --active 1-3
python tools/auto_hitbox.py hero jump_kick --active 1-2 --limb leg
```

**Swapping in a face from a close-up** (a different expression): use
`--from-image` with a picture or sheet, and `--pose N` to pick a pose from it
(same numbering as the import preview). The head is scaled and positioned
automatically to match the hood outline, and several frames can be patched at once:

```powershell
python tools/patch_frame.py hero punch --from-image raw/hero_idle2.jpg --pose 6 --to 2 3 --region 78,35,50,44
```

The source can also be another game sprite, for example a good face from one
animation copied onto another. The brute's walk got the face from his guard pose:

```powershell
python tools/patch_frame.py brute walk --from-image content/enemies/brute/idle.png --pose 1 --to 4 --region 70,11,66,48 --clear-top 0.7 --scale 1.0
```

- `--scale 1.0`: the source is already at game size, so don't resample it.
  Resampling pixel art by a few percent creates light seams.
- `--clear-top 0.7`: erase the old head in the top 70% of the region first, so
  no old hair or outline peeks out around the new head.
- If the head sits in a different place in each frame (a walk bobs), patch
  the frames one at a time, each with its own `--region`.

**Building one animation from the best frames of several renders:** list
every sheet with `--add`, pick the poses with `--order`, and use
`--ref-pose 1` so each sheet is scaled on its own (Flow draws each render at a
slightly different size). This only works if pose 1 of every sheet is the same
upright guard. Ally's knockout punch takes poses from four renders:

```powershell
python tools/import_sprites.py raw/hero_puch_frame1_2_4.jpg hero knockout --add raw/hero_punch_frame3.jpg --add raw/hero_punch_frame1_2.jpg --add raw/hero_punch_frame2_4.jpg --ref-pose 1 --height 150 --filter lanczos --shrink 3 --order 1,2,7,7,4 --fps 11 --once
```

**Expression variants:** a move can play one of several animations at random,
for example neutral, smiling and fierce versions of the same punch. All
variants must have the same frame count, because they share `active` and the hitbox:

```json
"animation": "knockout",
"variants": { "knockout": 5, "knockout_smile": 3, "knockout_fierce": 1 }
```

The numbers are weights: here the fierce one plays about once in nine punches.

**Mixing sheets:** `--add other_sheet.png` makes poses from a second sheet
available to `--order`, numbered after the first sheet's poses. The punch was built this way:
`import_sprites.py raw/hero_punch.jpg hero punch --frames 4 --add raw/hero_idle2.jpg --order 5,2,2,5`
(the idle guard, the jab twice, then the guard again).

### 4. Play

Press **F5** in the game to reload everything. Press **F1** to see the boxes in action.

### Backgrounds, props, portraits, effects, HUD

```powershell
# One long background painting (no characters, eye-level side view,
# walkable floor in the bottom third of the image):
python tools/import_layer.py raw/alley.png street alley --no-repeat

# Distant skyline that scrolls slower and repeats:
python tools/import_layer.py raw/skyline.png street skyline --parallax 0.3

# Prop on green, drawn IN FRONT of the fighters:
python tools/import_layer.py raw/fence.png street fence --key --front --parallax 1.2 --x 900 --height 200 --no-repeat

# HUD portrait (head and shoulders):
python tools/import_portrait.py raw/hero_face.png hero
```

* After importing a background, match `"floor": [top, bottom]` in `stage.json`
  to the walkable ground in the picture (F1 shows it as green lines). For a
  non-repeating painting, set `"length"` to its width, which the tool reports.
* **Effects** (`content/effects/`) are strips like sprites: `hit.png` (4 frames of 64x64),
  `hit_big.png` (5 of 112x112), `dust.png` (5 of 96x48). Replace them with your own
  art. To change sizes or frame counts, or add new ones, use `"effects"` in `game.json`.
  A move can use a specific one with `"hit_effect": "name"`.
* **HUD** (`content/ui/`): `portrait_frame.png` (the window in the middle stays
  transparent), `bar_frame.png` (the fill goes inside `bar_inset`) and `go.png`.
  For a pixel font, put a `.ttf` in `content/ui/` and set
  `"ui": {"font": "ui/yourfont.ttf", "font_size": 16}` in `game.json`.

### Doing it by hand (Aseprite etc.)

You can always skip the importer. Each animation is a horizontal strip of
128x128 frames with the character facing right and the feet at (64, 124),
drawn as real pixel art at 384x216 scale.
`art_guides/<fighter>/<anim>_guide.png` (made by
`python tools/make_placeholders.py --guides`) shows the anchor and boxes to paint over.

---

## Adding content

### A new move

Example: forward + attack does a shoulder charge.

1. Import the art: `python tools/import_sprites.py raw/charge.png hero charge --frames 5 --once`
2. Add the move to `fighter.json` under `"moves"`:
   ```json
   "charge": {
     "animation": "charge",
     "input": "attack",
     "hold": "forward",
     "damage": 15,
     "active": [1, 3],
     "lunge": 320,
     "knockdown": true,
     "knockback": 330
   }
   ```
3. Open the viewer, Tab to the charge's hitbox, and drag it over the shoulder.
4. Press F5 in the game. Forward + Attack now charges and plain Attack still punches.

| move key | meaning |
|---|---|
| `input` | `attack`, `jump` or `special` |
| `when` | `ground` or `air` |
| `hold` | require a direction: `forward`, `back`, `up`, `down` |
| `damage`, `knockback`, `hitstun` | how hard it hits |
| `knockdown`, `launch` | send the victim flying (`launch` = upward speed, about 400–550) |
| `hitbox`, `active` | where and when it hits (easiest to set in the viewer) |
| `depth_range` | how far apart on the floor a hit still connects |
| `lunge` | move forward while attacking |
| `hitstop` | freeze-frame on impact, for a heavier feel |
| `chain`, `chain_from_frame`, `chain_requires_hit`, `chain_only` | combos (jab1 → jab2 → uppercut) |
| `sfx`, `hit_sfx`, `hit_effect` | sound and effect names |

### A new enemy

```powershell
python tools/new_fighter.py enemy brute
python tools/import_sprites.py raw/brute_idle.png brute idle --frames 4 --height 165
```

Then tune `hp`, `walk_speed` and the `ai` block in its `fighter.json`, and add
`{ "enemy": "brute", "side": "right" }` to a wave in `stage.json`.

| ai key | meaning |
|---|---|
| `moves` | which of its moves it uses |
| `attack_range`, `depth_tolerance` | how close and how lined up before it swings |
| `keep_distance` | how far it hovers while waiting for its turn |
| `cooldown` | `[min, max]` seconds between attacks |
| `aggression` | 0 to 1, chance it attacks when it can |
| `reaction` | `[min, max]` seconds between decisions (lower is sharper) |
| `speed_scale` | fraction of `walk_speed` it actually uses |

### Dodging instead of getting hit (Ally)

With `"on_hit": "dodge"` in a fighter's `fighter.json`, that fighter never gets
hurt or knocked down. Every hit that would land becomes a quick dodge away from
the attacker, shown with blue afterimages. The hit's damage drains `hp`, which
the HUD shows as the invincibility meter. When the meter is empty, the next hit
gets through: she blinks out, a life is used, and she drops back in with a full
meter. `dodge_speed` and `dodge_time` tune the dodge. An optional `"dodge"`
animation is used if you add one; otherwise the current pose slides.
Characters set up this way don't need `hurt`, `knockdown` or `getup` animations.

### Unfinished characters: procedural stand-ins

A fighter can go into the game with just one pose. When a state's animation
doesn't exist yet, the pose that stands in for it moves procedurally:

- walk: bobs
- attack: leans back, then lunges
- hurt: recoils
- knockdown: tips over and lies flat
- get-up: rotates back up

To give an attack timing before its art exists, point it at `idle.png` with
more frames and a motion. The frames are copies of the pose; `active` decides
when it hits, and the frames before that are the wind-up:

```json
"swing": { "file": "idle.png", "frames": 4, "fps": 5, "loop": false, "motion": "lunge" }
```

When the real sheet is imported, the importer replaces the file and frame
count. Remove the `"motion"` line then, unless you want both.

Also on fighters: `"armor": true` means hits don't interrupt its attacks (the
brute). Every hit flashes the victim white for a moment.

### Intro pose

If the player character has an `"intro"` animation, it plays at the start of
each stage for about 1.5 seconds, then she drops into her guard. Pressing
anything skips it. Ally's is the front-view standing pose.

### Your own character

Import straight into `hero`, or make a new one with
`python tools/new_fighter.py character myname --from hero` and set
`"player": "myname"` in `content/game.json`. The `"name"` in `fighter.json` is
what the HUD shows.

### A new stage

Copy `content/stages/street`, import new layers, adjust `floor`, `length` and
`waves`, and add the folder name to `"stages"` in `game.json`. Stages play in that order.

---

## When something is wrong

* **Typo in a JSON file:** the game and the viewer show a red error naming the
  file and key (with a "did you mean" hint). Fix it and press F5.
* **Missing PNG:** a placeholder is drawn and the console names the file.
* **Bad import:** open the preview in `art_guides/`. Red boxes show what was
  detected as poses. The old PNG is in the fighter's `_backup/` folder.
* `python tools/make_placeholders.py` fills in any missing files and never
  overwrites existing art unless you pass `--force`.

## Engine notes (for growing the code)

* `engine/fighter.py`: the state machine (idle, walk, jump, attack, hurt,
  knockdown, down, getup, dead), physics and move selection.
* `engine/controllers.py`: the player and the AI both produce the same `Intent`,
  so a second player or a boss AI plugs in here.
* `engine/world.py`: camera, waves, hit detection, effects and draw order.
* `engine/content.py`: the JSON schema. To add a feature, add a field to the
  dataclass there and read it in the engine.
