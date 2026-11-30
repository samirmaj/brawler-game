"""Animation viewer, hitbox editor and pixel editor. Reloads automatically
whenever you save a PNG or fighter.json, so keep it open next to your art program.

    python tools/viewer.py hero

VIEW      Up/Down  pick animation       Space  play/pause
          Left/Right  step frame        click a thumbnail to jump to it
          F  flip facing   G  grid   H  show/hide boxes   +/- or mouse wheel  zoom
          middle mouse drag  pan        0  reset view     Esc  quit
          O  onion skin: show the previous frame (or the first frame) faintly behind this one,
             to check that feet / hips / head stay put
          A  audit this animation and approve it if nothing FAILs (see tools/audit_sprites.py)
          C  changes: mark (red) pixels that changed since the previous frame although that part
             of the body didn't move - flicker like a hair strand flipping. Real motion isn't marked.

BOXES     (changes are saved to the files immediately; old PNGs go to _backup/)
          Drag with the mouse     draw a box (the selected box below)
          Tab                     select: hurtbox / hitbox of each move on this animation
          [  and  ]               set the selected move's first / last ACTIVE frame to this frame
          Shift + arrow keys      nudge the current frame's pixels by 1px (fix wobbly frames)

PIXELS    E  toggle pixel edit mode, then on the current frame:
          left mouse              paint / erase / blend (drag for strokes)
          right mouse             pick the colour under the cursor (eyedropper)
          P  paint   X  erase   B  blend (softens hard seams by averaging with neighbours)
          V  copy from the previous frame (where that body part was there): undo flicker by hand
          K  with changes on (C): copy ALL marked pixels of this frame from the previous frame
          1 2 3  brush size       Ctrl+Z  undo
          Every stroke is saved right away; the first change to a file backs it up to _backup/.
          Hand edits survive re-imports and rebuilds: they're kept in edits/<animation>.png
          (see tools/editlayer.py) and painted back on after every new import.
"""
import json
import math
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from engine import jsonfmt  # noqa: E402
from engine.animation import Animator  # noqa: E402
from engine.assets import Assets  # noqa: E402
from engine.content import ContentError, load_fighter  # noqa: E402
from engine.settings import CONTENT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import editlayer  # noqa: E402
import pixelart  # noqa: E402

W, H = 960, 600
FEET = (590, 440)        # where the anchor is drawn (before panning)
THUMB_Y, THUMB_H = 478, 110

HURT_COL, HIT_COL, SEL_COL = (60, 140, 255), (255, 50, 50), (255, 230, 80)


def find_folder(fid):
    for kind in ("characters", "enemies"):
        p = CONTENT / kind / fid
        if (p / "fighter.json").exists():
            return p
    sys.exit(f"No fighter '{fid}' in content/characters or content/enemies")


class Viewer:
    def __init__(self, folder: Path):
        self.folder = folder
        self.screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
        self.font = pygame.font.Font(None, 18)
        self.small = pygame.font.Font(None, 16)
        self.assets = Assets()
        self.fd = self.sprites = None
        self.error = None
        self.msg, self.msg_t = "", 0.0
        self.sel = 0
        self.names = []
        self.anim = None
        self.paused = False
        self.facing = 1
        self.boxes = self.grid = True
        self.zoom = 2
        self.pan = [0, 0]
        self.panning = None
        self.target = 0          # 0 = hurtbox, 1.. = moves on this animation
        self.drag = None
        self.backed_up = set()
        # pixel editing
        self.edit = False
        self.tool = "paint"
        self.brush = 1
        self.color = pygame.Color(20, 16, 24, 255)
        self.strip = None        # working copy of the current animation's PNG
        self.undo = []
        self.stroke = None       # last painted pixel while the mouse is held
        self.view = (0, 0, 1)    # frame top-left on screen + zoom, for mouse mapping
        self.onion = 0           # 0 off, 1 previous frame, 2 first frame
        self.changes = False     # C: mark flicker against the previous frame
        self._chg = {}           # cache: (anim, frame, version) -> (mask, offsets)
        self.version = 0         # bumps on every saved stroke
        self.hand_edits = 0
        self.reload()

    # ---------------------------------------------------------------- files
    def snapshot(self):
        return {p: p.stat().st_mtime for p in self.folder.iterdir() if p.is_file()}

    def reload(self):
        keep_name = self.names[self.sel] if self.names else None
        keep_time = self.anim.time if self.anim else 0
        self.assets.clear()
        try:
            self.fd = load_fighter(self.folder)
            self.sprites = self.assets.sprite_set(self.fd)
            self.error = None
        except ContentError as e:
            self.error = str(e)
        self.mtimes = self.snapshot()
        if self.fd:
            self.names = list(self.fd.animations)
            self.sel = self.names.index(keep_name) if keep_name in self.names else 0
            self.anim = Animator(self.fd.animations)
            self.anim.play(self.names[self.sel])
            self.anim.time = keep_time
            if self.edit:
                self.load_strip()
        pygame.display.set_caption(f"viewer - {self.folder.name}")

    def say(self, s):
        self.msg, self.msg_t = s, 3.0
        print(s)

    def edit_json(self, fn):
        p = self.folder / "fighter.json"
        raw = json.loads(p.read_text(encoding="utf-8"))
        fn(raw)
        jsonfmt.save(p, raw)
        self.reload()

    def backup(self, path: Path):
        if path in self.backed_up or not path.exists():
            return
        bdir = self.folder / "_backup"
        bdir.mkdir(exist_ok=True)
        shutil.copy2(path, bdir / f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        self.backed_up.add(path)

    # ---------------------------------------------------------------- boxes
    def moves_here(self):
        a = self.names[self.sel]
        return [m for m in self.fd.moves.values() if m.animation == a or a in m.variants]

    def target_name(self):
        moves = self.moves_here()
        if self.target == 0 or self.target > len(moves):
            return "hurtbox", None
        m = moves[self.target - 1]
        return f"hitbox of '{m.name}'", m

    def feet(self):
        return FEET[0] + self.pan[0], FEET[1] + self.pan[1]

    def to_local(self, pos):
        z = self.zoom
        cx, cy = self.feet()
        return (pos[0] - cx) / z, (pos[1] - cy) / z

    def save_box(self, p0, p1):
        x0, y0 = self.to_local(p0)
        x1, y1 = self.to_local(p1)
        bx, by = round(min(x0, x1)), round(min(y0, y1))
        bw, bh = max(1, round(abs(x1 - x0))), max(1, round(abs(y1 - y0)))
        if self.facing < 0:
            bx = -bx - bw  # store as facing right
        label, m = self.target_name()
        box = [bx, by, bw, bh]

        def apply(raw):
            if m is None:
                raw["hurtbox"] = box
            else:
                raw["moves"][m.name]["hitbox"] = box
        self.edit_json(apply)
        self.say(f"saved {label} = {box}")

    def set_active(self, which):
        label, m = self.target_name()
        if m is None:
            moves = self.moves_here()
            if not moves:
                self.say("no move uses this animation")
                return
            m = moves[0]
        f = self.anim.frame
        a0, a1 = m.active
        new = [f, max(f, a1)] if which == 0 else [min(a0, f), f]

        def apply(raw):
            raw["moves"][m.name]["active"] = new
        self.edit_json(apply)
        self.say(f"'{m.name}' active frames = {new}")

    def nudge(self, dx, dy):
        a = self.fd.animations[self.names[self.sel]]
        path = self.folder / a.file
        fw, fh = self.fd.frame_size
        i = self.anim.frame
        sheet = pygame.Surface((fw * a.frames, fh), pygame.SRCALPHA)
        for n in range(a.frames):
            sheet.blit(self.sprites.frame(a.name, n, 1), (n * fw, 0))
        frame = self.sprites.frame(a.name, i, 1).copy()
        sheet.fill((0, 0, 0, 0), (i * fw, 0, fw, fh))
        sheet.set_clip((i * fw, 0, fw, fh))
        sheet.blit(frame, (i * fw + dx, dy))
        sheet.set_clip(None)
        self.backup(path)
        pygame.image.save(sheet, str(path))
        self.reload()
        self.paused = True
        self.say(f"frame {i + 1} nudged {dx:+d},{dy:+d}")

    def approve(self):
        from audit_sprites import audit_animation
        name = self.names[self.sel]
        raw = json.loads((self.folder / "fighter.json").read_text(encoding="utf-8"))
        verdicts, _ = audit_animation(self.folder, raw, name)
        fails = [c for c, (s, w, fr) in verdicts.items() if s == "FAIL"]
        warns = [c for c, (s, w, fr) in verdicts.items() if s == "WARN"]
        if fails:
            self.say(f"'{name}' not approved - FAIL: {', '.join(fails)} (see art_guides/{self.folder.name}/audit_{name}.png)")
            return

        def apply(raw):
            raw["animations"][name]["status"] = "approved"
        self.edit_json(apply)
        self.say(f"'{name}' approved" + (f" (warnings: {', '.join(warns)})" if warns else ""))

    # ---------------------------------------------------------------- pixels
    def strip_path(self):
        return self.folder / self.fd.animations[self.names[self.sel]].file

    def load_strip(self):
        a = self.fd.animations[self.names[self.sel]]
        fw, fh = self.fd.frame_size
        path = self.strip_path()
        if path.exists():
            self.strip = pygame.image.load(str(path)).convert_alpha()
            pp = editlayer.pristine_path(self.folder, path.name)
            if not pp.exists():   # imported before edit layers existed: today's art is the base
                pp.parent.mkdir(exist_ok=True)
                shutil.copy2(path, pp)
            e = editlayer.capture(self.folder, path.name)
            self.hand_edits = editlayer.count(e) if e is not None else 0
        else:  # placeholder art: start from what's on screen
            self.strip = pygame.Surface((fw * a.frames, fh), pygame.SRCALPHA)
            for n in range(a.frames):
                self.strip.blit(self.sprites.frame(a.name, n, 1), (n * fw, 0))
        self.undo = []

    def save_strip(self):
        path = self.strip_path()
        self.backup(path)
        pygame.image.save(self.strip, str(path))
        e = editlayer.capture(self.folder, path.name)   # keep the hand edits for future re-imports
        self.hand_edits = editlayer.count(e) if e is not None else 0
        self.version += 1
        # update the live sprites without a full reload (keeps the undo history)
        self.assets.clear()
        self.sprites = self.assets.sprite_set(self.fd)
        self.mtimes = self.snapshot()

    def mouse_pixel(self, pos):
        """Screen position -> (x, y) inside the current frame (facing right), or None."""
        ox, oy, z = self.view
        fw, fh = self.fd.frame_size
        x, y = int((pos[0] - ox) // z), int((pos[1] - oy) // z)
        if self.facing < 0:
            x = fw - 1 - x
        if 0 <= x < fw and 0 <= y < fh:
            return x, y
        return None

    def apply_brush(self, px, py):
        fw, fh = self.fd.frame_size
        base = self.anim.frame * fw
        r = self.brush - 1
        src = self.strip.copy() if self.tool == "blend" else None
        for y in range(py - r, py + r + 1):
            for x in range(px - r, px + r + 1):
                if not (0 <= x < fw and 0 <= y < fh):
                    continue
                sx = base + x
                if self.tool == "copy":
                    j = self.prev_frame()
                    if j is None:
                        continue
                    _, offs = self.change_data()
                    dy, dx = (int(v) for v in offs[y, x])
                    yy, xx = y + dy, x + dx
                    if 0 <= xx < fw and 0 <= yy < fh:
                        self.strip.set_at((sx, y), self.strip.get_at((j * fw + xx, yy)))
                elif self.tool == "paint":
                    self.strip.set_at((sx, y), self.color)
                elif self.tool == "erase":
                    self.strip.set_at((sx, y), (0, 0, 0, 0))
                elif self.tool == "blend":
                    c = src.get_at((sx, y))
                    if c.a == 0:
                        continue
                    acc, n = [0, 0, 0], 0
                    for yy in range(y - 1, y + 2):
                        for xx in range(x - 1, x + 2):
                            if 0 <= xx < fw and 0 <= yy < fh:
                                nc = src.get_at((base + xx, yy))
                                if nc.a:
                                    acc[0] += nc.r
                                    acc[1] += nc.g
                                    acc[2] += nc.b
                                    n += 1
                    self.strip.set_at((sx, y), (acc[0] // n, acc[1] // n, acc[2] // n, c.a))

    # ---------------------------------------------------------------- changes between frames
    def frame_array(self, n):
        fw, fh = self.fd.frame_size
        a = self.fd.animations[self.names[self.sel]]
        src = (self.strip.subsurface((n * fw, 0, fw, fh)) if self.edit and self.strip is not None
               else self.sprites.frame(a.name, n, 1))
        return np.frombuffer(pygame.image.tobytes(src, "RGBA"), np.uint8).reshape(fh, fw, 4)

    def prev_frame(self):
        a = self.anim.anim
        i = self.anim.frame
        if a.frames < 2 or (i == 0 and not a.loop):
            return None
        return (i - 1) % a.frames

    def change_data(self):
        """(flicker mask, offsets into the previous frame) for the current frame."""
        i, j = self.anim.frame, self.prev_frame()
        if j is None:
            return None, None
        key = (self.names[self.sel], i, self.version, self.edit)
        if key not in self._chg:
            if len(self._chg) > 64:
                self._chg.clear()
            self._chg[key] = pixelart.frame_changes(self.frame_array(j), self.frame_array(i))
        return self._chg[key]

    def copy_all_changes(self):
        mask, offs = self.change_data()
        j = self.prev_frame()
        if mask is None or not mask.any():
            self.say("nothing marked on this frame")
            return
        fw, fh = self.fd.frame_size
        base = self.anim.frame * fw
        self.undo.append(self.strip.copy())
        self.undo = self.undo[-40:]
        n = 0
        for y, x in zip(*np.nonzero(mask)):
            dy, dx = (int(v) for v in offs[y, x])
            yy, xx = y + dy, x + dx
            if 0 <= xx < fw and 0 <= yy < fh:
                self.strip.set_at((base + x, y), self.strip.get_at((j * fw + xx, yy)))
                n += 1
        self.save_strip()
        self.say(f"copied {n} marked px from frame {j + 1} (Ctrl+Z to undo)")

    def paint_line(self, p0, p1):
        (x0, y0), (x1, y1) = p0, p1
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for t in range(steps + 1):
            self.apply_brush(round(x0 + (x1 - x0) * t / steps), round(y0 + (y1 - y0) * t / steps))

    # ---------------------------------------------------------------- loop
    def run(self):
        clock = pygame.time.Clock()
        check = 0.0
        while True:
            dt = clock.tick(60) / 1000
            check += dt
            self.msg_t -= dt
            if check > 0.5:
                check = 0
                if self.snapshot() != self.mtimes and not self.stroke:
                    self.reload()
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    return
                if self.fd and self.anim:
                    if self.handle(e) is False:
                        return
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                    return
            if self.anim and not self.paused and not self.edit:
                self.anim.update(dt)
                if self.anim.finished:
                    self.anim.time = 0
            self.draw()
            pygame.display.flip()

    def handle(self, e):
        if e.type == pygame.KEYDOWN:
            k, shift, ctrl = e.key, e.mod & pygame.KMOD_SHIFT, e.mod & pygame.KMOD_CTRL
            a = self.anim.anim
            if k == pygame.K_ESCAPE:
                return False
            if k == pygame.K_o:
                self.onion = (self.onion + 1) % 3
                self.say(["onion skin off", "onion skin: previous frame", "onion skin: first frame"][self.onion])
                return
            if k == pygame.K_c:
                self.changes = not self.changes
                self.paused = True
                self.say("changes: red = changed since the previous frame without moving (flicker)"
                         if self.changes else "changes off")
                return
            if k == pygame.K_a and not self.edit:
                self.approve()
                return
            if k == pygame.K_e:
                self.edit = not self.edit
                self.paused = True
                if self.edit:
                    self.load_strip()
                    self.zoom = max(self.zoom, 3)
                    # start with the top of the frame (the head) in view; middle-drag pans
                    self.pan = [0, 10 + self.fd.anchor[1] * self.zoom - FEET[1]]
                    self.say("pixel edit mode: left paint, right pick colour, P/X/B tools, 1-3 size, Ctrl+Z undo")
                else:
                    self.strip = None
                    self.reload()
                return
            if self.edit:
                if k == pygame.K_p:
                    self.tool = "paint"
                elif k == pygame.K_x:
                    self.tool = "erase"
                elif k == pygame.K_b:
                    self.tool = "blend"
                elif k == pygame.K_v:
                    self.tool = "copy"
                elif k == pygame.K_k and self.changes:
                    self.copy_all_changes()
                    return
                elif k in (pygame.K_1, pygame.K_2, pygame.K_3):
                    self.brush = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3}[k]
                elif k == pygame.K_z and ctrl:
                    if self.undo:
                        self.strip = self.undo.pop()
                        self.save_strip()
                        self.say("undone")
                    return
            if shift and k in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN) and not self.edit:
                d = {pygame.K_LEFT: (-1, 0), pygame.K_RIGHT: (1, 0), pygame.K_UP: (0, -1), pygame.K_DOWN: (0, 1)}[k]
                self.nudge(d[0] * self.facing, d[1])
            elif k in (pygame.K_UP, pygame.K_DOWN):
                self.sel = (self.sel + (1 if k == pygame.K_DOWN else -1)) % len(self.names)
                self.anim.play(self.names[self.sel])
                self.target = 1 if self.moves_here() else 0
                if self.edit:
                    self.load_strip()
            elif k in (pygame.K_LEFT, pygame.K_RIGHT):
                self.paused = True
                f = (self.anim.frame + (1 if k == pygame.K_RIGHT else -1)) % a.frames
                self.anim.time = self.anim.frame_start(f)
            elif k == pygame.K_SPACE and not self.edit:
                self.paused = not self.paused
            elif k == pygame.K_TAB:
                self.target = (self.target + 1) % (len(self.moves_here()) + 1)
            elif k == pygame.K_LEFTBRACKET:
                self.set_active(0)
            elif k == pygame.K_RIGHTBRACKET:
                self.set_active(1)
            elif k == pygame.K_f:
                self.facing = -self.facing
            elif k == pygame.K_h:
                self.boxes = not self.boxes
            elif k == pygame.K_g:
                self.grid = not self.grid
            elif k == pygame.K_0:
                self.pan = [0, 0]
                self.zoom = 2
            elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.zoom = min(10, self.zoom + 1)
            elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.zoom = max(1, self.zoom - 1)
        elif e.type == pygame.MOUSEWHEEL:
            self.zoom = max(1, min(10, self.zoom + (1 if e.y > 0 else -1)))
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 2:
            self.panning = (e.pos, list(self.pan))
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 2:
            self.panning = None
        elif e.type == pygame.MOUSEMOTION and self.panning:
            (sx, sy), (px, py) = self.panning
            self.pan = [px + e.pos[0] - sx, py + e.pos[1] - sy]
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[1] >= THUMB_Y:
            fw = self.thumb_w()
            n = (e.pos[0] - 180) // (fw + 4)
            if 0 <= n < self.anim.anim.frames:
                self.paused = True
                self.anim.time = self.anim.frame_start(n)
        elif self.edit:
            # ---- pixel editing
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 3:
                p = self.mouse_pixel(e.pos)
                if p:
                    fw = self.fd.frame_size[0]
                    c = self.strip.get_at((self.anim.frame * fw + p[0], p[1]))
                    if c.a:
                        self.color = pygame.Color(c.r, c.g, c.b, 255)
                        self.tool = "paint"
                        self.say(f"picked colour {tuple(self.color)[:3]}")
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                p = self.mouse_pixel(e.pos)
                if p:
                    self.undo.append(self.strip.copy())
                    self.undo = self.undo[-40:]
                    self.apply_brush(*p)
                    self.stroke = p
            elif e.type == pygame.MOUSEMOTION and self.stroke:
                p = self.mouse_pixel(e.pos)
                if p and p != self.stroke:
                    self.paint_line(self.stroke, p)
                    self.stroke = p
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.stroke:
                self.stroke = None
                self.save_strip()
        else:
            # ---- box editing
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[0] > 180:
                self.paused = True
                self.drag = [e.pos, e.pos]
            elif e.type == pygame.MOUSEMOTION and self.drag:
                self.drag[1] = e.pos
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.drag:
                p0, p1 = self.drag[0], e.pos
                self.drag = None
                if abs(p1[0] - p0[0]) > 3 and abs(p1[1] - p0[1]) > 3:
                    self.save_box(p0, p1)

    # ---------------------------------------------------------------- draw
    def text(self, s, pos, col=(230, 230, 240), font=None):
        self.screen.blit((font or self.font).render(s, True, col), pos)

    def thumb_w(self):
        fw, fh = self.fd.frame_size
        return round(fw * (THUMB_H - 10) / fh)

    def current_image(self, a, i, plain=False):
        if self.edit and self.strip is not None:
            fw, fh = self.fd.frame_size
            img = self.strip.subsurface((i * fw, 0, fw, fh))
            return img if self.facing > 0 else pygame.transform.flip(img, True, False), 0
        rise = 0
        if a.breathe and not plain:
            amp, period = a.breathe
            rise = round(amp * (0.5 - 0.5 * math.cos(2 * math.pi * self.anim.time / period)))
        img = (self.sprites.breathing(a.name, i, self.facing, rise) if rise
               else self.sprites.frame(a.name, i, self.facing))
        return img, rise

    def changes_label(self):
        if not self.changes:
            return ""
        mask, _ = self.change_data()
        return "   [changes: " + (f"{int(mask.sum())} px]" if mask is not None else "first frame]")

    def draw(self):
        s = self.screen
        s.fill((34, 30, 44))
        fd, an = self.fd, self.anim
        if fd and an:
            a = an.anim
            fw, fh = fd.frame_size
            ax, ay = fd.anchor
            i = an.frame
            z = self.zoom
            cx, cy = self.feet()
            fax = ax if self.facing > 0 else fw - ax
            ox, oy = cx - fax * z, cy - ay * z
            self.view = (ox, oy, z)
            s.set_clip((180, 0, W - 180, THUMB_Y - 4))
            if self.grid:
                cell = 8 * z
                for gx in range(0, fw, 8):
                    for gy in range(0, fh, 8):
                        if (gx // 8 + gy // 8) % 2:
                            s.fill((44, 40, 56), (ox + gx * z, oy + gy * z, cell, cell))
                pygame.draw.rect(s, (90, 90, 110), (ox, oy, fw * z, fh * z), 1)
            pygame.draw.line(s, (60, 130, 60), (190, cy), (W - 10, cy))
            if self.onion and a.frames > 1:
                j = (i - 1) % a.frames if self.onion == 1 else 0
                if j != i:
                    ghost, _ = self.current_image(a, j, plain=True)
                    ghost = pygame.transform.scale(ghost, (fw * z, fh * z)).copy()
                    ghost.fill((255, 120, 220, 0), special_flags=pygame.BLEND_RGBA_MAX)  # pink tint
                    ghost.set_alpha(80)
                    s.blit(ghost, (ox, oy))
            img, rise = self.current_image(a, i)
            s.blit(pygame.transform.scale(img, (fw * z, (fh + rise) * z)), (ox, oy - rise * z))
            if self.changes:
                mask, _ = self.change_data()
                if mask is not None:
                    for py, px in zip(*np.nonzero(mask)):
                        sx = px if self.facing > 0 else fw - 1 - px
                        pygame.draw.rect(s, (255, 40, 40), (ox + sx * z, oy + py * z, max(1, z), max(1, z)),
                                         1 if z >= 3 else 0)
            if self.edit and z >= 4:  # pixel grid when zoomed in
                for gx in range(0, fw + 1):
                    pygame.draw.line(s, (255, 255, 255, 20), (ox + gx * z, oy), (ox + gx * z, oy + fh * z))
                for gy in range(0, fh + 1):
                    pygame.draw.line(s, (255, 255, 255, 20), (ox, oy + gy * z), (ox + fw * z, oy + gy * z))

            label, target_move = self.target_name()
            live = []
            if self.boxes and not self.edit:
                def box(b, col, width=1):
                    bx, by, bw, bh = b
                    if self.facing < 0:
                        bx = -bx - bw
                    pygame.draw.rect(s, col, (cx + bx * z, cy + by * z, bw * z, bh * z), width)
                box(fd.hurtbox, SEL_COL if target_move is None else HURT_COL, 2 if target_move is None else 1)
                for m in self.moves_here():
                    on = m.active[0] <= i <= m.active[1]
                    if on:
                        live.append(m.name)
                    if on or m is target_move:
                        col = SEL_COL if m is target_move else HIT_COL
                        box(m.hitbox, col if on else (120, 110, 60), 2 if m is target_move else 1)
                pygame.draw.line(s, (255, 220, 0), (cx - 6, cy), (cx + 6, cy))
                pygame.draw.line(s, (255, 220, 0), (cx, cy - 6), (cx, cy + 6))
            if self.drag:
                (x0, y0), (x1, y1) = self.drag
                pygame.draw.rect(s, SEL_COL, (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)), 1)
            if self.edit:  # brush cursor
                p = self.mouse_pixel(pygame.mouse.get_pos())
                if p:
                    r = self.brush - 1
                    sx = p[0] if self.facing > 0 else fw - 1 - p[0]
                    pygame.draw.rect(s, (255, 255, 255), (ox + (sx - r) * z, oy + (p[1] - r) * z,
                                                          (2 * r + 1) * z, (2 * r + 1) * z), 1)
            s.set_clip(None)

            # left column: animations, then boxes or pixel tools
            self.text("ANIMATIONS", (10, 10), (150, 150, 180))
            for n, name in enumerate(self.names):
                col = SEL_COL if n == self.sel else (180, 180, 200)
                self.text(("> " if n == self.sel else "   ") + name, (10, 30 + n * 18), col)
            y = 40 + len(self.names) * 18
            if self.edit:
                self.text("PIXEL EDIT (E to leave)", (10, y), (255, 150, 150))
                tools = (("P", "paint"), ("X", "erase"), ("B", "blend"), ("V", "copy"))
                for k, (key, name) in enumerate(tools):
                    col = SEL_COL if self.tool == name else (180, 180, 200)
                    self.text(f"{key}  {name}" + ("  (from prev. frame)" if name == "copy" else ""),
                              (10, y + 20 + k * 18), col)
                y += 18
                self.text(f"brush {self.brush}px  (1 2 3)", (10, y + 78))
                self.text("colour", (10, y + 98))
                s.fill(self.color, (64, y + 96, 28, 16))
                pygame.draw.rect(s, (230, 230, 240), (64, y + 96, 28, 16), 1)
                self.text("right-click: pick", (10, y + 118), (150, 150, 180), self.small)
                self.text(f"Ctrl+Z undo ({len(self.undo)})", (10, y + 134), (150, 150, 180), self.small)
                self.text(f"hand edits kept: {self.hand_edits} px", (10, y + 150), (150, 220, 150), self.small)
                if self.changes:
                    self.text("K: copy all red px", (10, y + 166), (255, 150, 150), self.small)
                p = self.mouse_pixel(pygame.mouse.get_pos())
                if p:
                    self.text(f"pixel {p[0]},{p[1]}", (10, y + 184), (150, 150, 180), self.small)
            else:
                self.text("EDITING (Tab)", (10, y), (150, 150, 180))
                self.text(label, (10, y + 18), SEL_COL)
                if target_move:
                    self.text(f"active frames {target_move.active[0] + 1}-{target_move.active[1] + 1}", (10, y + 36))
                    self.text(f"hitbox {target_move.hitbox}", (10, y + 54), font=self.small)
                else:
                    self.text(f"hurtbox {fd.hurtbox}", (10, y + 36), font=self.small)

            # top line
            timing = (f"{a.durations[i]} ms" if a.durations else f"{a.fps:g} fps")
            self.text(f"{a.file}   frame {i + 1}/{a.frames}   {timing}   {'loop' if a.loop else 'once'}"
                      + ("   [paused]" if self.paused else "") + ("   [flipped]" if self.facing < 0 else "")
                      + ("   [PIXEL EDIT]" if self.edit else "") + f"   [{a.status}]"
                      + ("   [onion]" if self.onion else "") + self.changes_label(), (190, 10),
                      (140, 255, 140) if a.status == "approved" else (230, 230, 240))
            if live:
                self.text("HITBOX LIVE: " + ", ".join(live), (190, 30), (255, 120, 120))

            # thumbnails
            tw = self.thumb_w()
            for n in range(a.frames):
                x = 180 + n * (tw + 4)
                if x + tw > W:
                    break
                src = (self.strip.subsurface((n * fw, 0, fw, fh)) if self.edit and self.strip is not None
                       else self.sprites.frame(a.name, n, 1))
                th = pygame.transform.smoothscale(src, (tw, THUMB_H - 10))
                s.fill((44, 40, 56), (x, THUMB_Y, tw, THUMB_H - 10))
                s.blit(th, (x, THUMB_Y))
                if target_move and target_move.active[0] <= n <= target_move.active[1]:
                    s.fill(HIT_COL, (x, THUMB_Y + THUMB_H - 8, tw, 3))
                if n == i:
                    pygame.draw.rect(s, SEL_COL, (x, THUMB_Y, tw, THUMB_H - 10), 2)
            hint = ("left: paint   right: pick colour   P X B V tools   1-3 brush   C changes   K copy marked   "
                    "Ctrl+Z undo   wheel: zoom   middle-drag: pan   E: leave" if self.edit else
                    "drag: box   Tab: which box   [ ]: active frames   Shift+arrows: nudge   E: pixel edit   "
                    "O: onion   C: changes   A: audit+approve   wheel: zoom")
            self.text(hint, (10, H - 16), (120, 120, 150), self.small)
        if self.msg_t > 0:
            self.text(self.msg, (190, 50), (140, 255, 140))
        if self.error:
            pygame.draw.rect(s, (90, 0, 0), (0, H - 60, W, 44))
            self.text(self.error[:130], (8, H - 56), (255, 180, 180), self.small)
            self.text(self.error[130:260], (8, H - 38), (255, 180, 180), self.small)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = find_folder(sys.argv[1])
    pygame.init()
    Viewer(folder).run()
    pygame.quit()


if __name__ == "__main__":
    main()
