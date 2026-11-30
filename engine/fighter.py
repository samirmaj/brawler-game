"""A Fighter is anything that walks around and hits/gets hit: the player and
every enemy. Behaviour comes from its FighterDef (JSON) and its Controller.

Coordinates:
    x  - horizontal position in the stage
    y  - depth on the floor (higher = closer to the camera, drawn lower)
    z  - height above the floor (jumping / flying)
Screen position of the feet = (x - camera_x, y - z).
"""
from __future__ import annotations

import math

import pygame

from .animation import Animator
from .controllers import Controller, Intent
from .settings import GRAVITY, u


# When a state's animation doesn't exist yet, the pose that stands in for it
# gets this procedural motion, so unfinished characters still read clearly.
STANDIN_MOTION = {"walk": "bob", "attack": "lunge", "hurt": "recoil",
                  "knockdown": "fall", "down": "fall", "dead": "fall", "getup": "rise"}


def _approach(v, target, amount):
    return min(v + amount, target) if v < target else max(v - amount, target)


class Fighter:
    def __init__(self, fdef, sprites, x, y, team, controller: Controller):
        self.fdef = fdef
        self.sprites = sprites
        self.x, self.y, self.z = float(x), float(y), 0.0
        self.vx = self.vy = self.vz = 0.0
        self.facing = 1
        self.team = team
        self.controller = controller
        self.hp = self.max_hp = fdef.hp
        self.anim = Animator(fdef.animations)
        self.state = "idle"
        self.state_time = 0.0
        self.stun = 0.0
        self.invuln = 0.0
        self.move = None
        self.move_hits: set = set()
        self.air_attacked = False
        self.remove = False
        self.flash = 0.0       # white hit-flash timer
        self.trail = []        # dodge afterimages: [x, y, z, anim, frame, facing, age]
        self._trail_t = 0.0

    # ------------------------------------------------------------------ queries
    @property
    def can_act(self):
        return self.state in ("idle", "walk")

    @property
    def targetable(self):
        return not self.remove and self.state not in ("dead", "down", "getup", "knockdown")

    @property
    def attack_active(self):
        m = self.move
        return self.state == "attack" and m is not None and m.active[0] <= self.anim.frame <= m.active[1]

    def _box(self, box):
        bx, by, bw, bh = box
        if self.facing < 0:
            bx = -bx - bw
        # x in stage space, y in "height space" relative to the floor (depth is checked separately)
        return pygame.FRect(self.x + bx, by - self.z, bw, bh)

    def hurtbox(self):
        return self._box(self.fdef.hurtbox)

    def hitbox(self):
        return self._box(self.move.hitbox)

    # ------------------------------------------------------------------ state
    def set_state(self, state, anim=None, restart=True):
        self.state = state
        self.state_time = 0.0
        if anim is not False:
            self.anim.play(anim or state, restart)

    def start_move(self, m, world):
        self.move = m
        self.move_hits = set()
        if m.when == "air":
            self.air_attacked = True
        anim = m.animation
        if m.variants:  # e.g. neutral / smiling / fierce versions of the same punch
            names = list(m.variants)
            anim = world.rng.choices(names, weights=[m.variants[n] for n in names])[0]
        self.set_state("attack", anim)
        world.sfx(m.sfx)

    def find_move(self, action, it: Intent, chain_from=None):
        air = self.z > 0 or self.vz > 0
        best = None
        for m in self.fdef.moves.values():
            if m.input != action or (m.when == "air") != air:
                continue
            if chain_from is not None:
                if m.name not in chain_from.chain:
                    continue
            elif m.chain_only:
                continue
            if m.hold:
                if self._holding(m.hold, it):
                    return m  # moves with a direction are more specific, prefer them
                continue
            best = best or m
        return best

    def _holding(self, d, it):
        return {"forward": it.mx * self.facing > 0, "back": it.mx * self.facing < 0,
                "up": it.my < 0, "down": it.my > 0}[d]

    def take_hit(self, attacker, m, world):
        """Returns False (missed), "dodge" (dodged, meter drained) or True (hit landed)."""
        if self.invuln > 0 or not self.targetable:
            return False
        self.hp = max(0, self.hp - m.damage)
        self.flash = 0.08
        if self.fdef.armor and self.state == "attack" and self.hp > 0:
            return True  # super armor: takes the damage but keeps swinging
        self.facing = -attacker.facing
        self.move = None
        direction = attacker.facing
        if self.fdef.on_hit == "dodge":
            if self.hp > 0:
                # slip away from the attacker; the hit only drains the meter
                self.vx, self.vy = direction * self.fdef.dodge_speed, 0
                self.invuln = self.fdef.dodge_time + 0.15
                self.set_state("dodge")
                world.sfx("whoosh")
                return "dodge"
            self.vx = self.vy = 0
            self.set_state("dead", anim=False)  # meter empty: she's out (blinks, then a life is used)
            return True
        if self.hp <= 0 or m.knockdown or self.z > 0:
            self.vz = m.launch or u(420)
            self.vx = direction * max(m.knockback, u(200))
            self.vy = 0
            self.set_state("knockdown")
        else:
            self.stun = m.hitstun
            self.vx = direction * m.knockback
            self.vy = 0
            self.set_state("hurt")
        return True

    # ------------------------------------------------------------------ update
    # ---------------------------------------------------------------- mood (facial expression)
    # An animation can have mood versions, e.g. "idle@smile" next to "idle": same frames,
    # another face. The player smiles when no enemy is close and right after a knockout;
    # with enemies close the plain (focused) animation plays. Attacks carry their own face.
    MOOD_RANGE = 220

    def _update_mood(self, dt, world):
        self.happy = max(0.0, getattr(self, "happy", 0.0) - dt)
        if self.team != "player":
            return
        near = any(f.team != self.team and f.targetable and abs(f.x - self.x) < u(self.MOOD_RANGE)
                   and abs(f.y - self.y) < u(90) for f in world.fighters)
        self.mood = "smile" if (self.happy > 0 or not near) else None

    def anim_name(self, name):
        mood = getattr(self, "mood", None)
        if mood and f"{name}@{mood}" in self.fdef.animations:
            return f"{name}@{mood}"
        return name

    def update(self, dt, world):
        self._update_mood(dt, world)
        it = self.controller.think(self, world, dt)
        self.state_time += dt
        self.invuln = max(0.0, self.invuln - dt)
        self.flash = max(0.0, self.flash - dt)
        st = self.state

        if st in ("idle", "walk"):
            self._ground(it, world)
        elif st == "jump":
            if not self.air_attacked:
                for a in sorted(it.actions):
                    m = self.find_move(a, it)
                    if m:
                        self.controller.consume(a)
                        self.start_move(m, world)
                        break
        elif st == "attack":
            self._attack(it, world)
        elif st == "hurt":
            self.vx = _approach(self.vx, 0, u(1000) * dt)
            if self.state_time >= self.stun:
                self.set_state("idle")
        elif st == "down":
            self.vx = _approach(self.vx, 0, u(1200) * dt)
            if self.state_time >= 0.7:
                if self.hp <= 0:
                    self.set_state("dead", anim=False)
                else:
                    self.set_state("getup")
                    self.invuln = 0.6
        elif st == "getup":
            if self.anim.finished or self.state_time > 0.6:
                self.set_state("idle")
        elif st == "dead":
            if self.state_time > 1.2:
                self.remove = True
        elif st == "intro":
            # stage-start pose: hold it, then drop into the guard (any input skips it)
            self.vx = self.vy = 0
            if self.state_time >= 1.5 or it.actions or it.mx or it.my:
                self.set_state("idle")
        elif st == "dodge":
            self.vx = _approach(self.vx, 0, self.fdef.dodge_speed / self.fdef.dodge_time * dt)
            if self.state_time - self._trail_t >= 0.035:  # afterimages
                self._trail_t = self.state_time
                self.trail.append([self.x, self.y, self.z, self.anim.name, self.anim.frame, self.facing, 0.0])
            if self.state_time >= self.fdef.dodge_time:
                self._trail_t = 0.0
                if self.z > 0:
                    self.air_attacked = True
                    self.set_state("jump", anim=False)
                else:
                    self.set_state("idle")

        for t in self.trail:
            t[6] += dt
        self.trail = [t for t in self.trail if t[6] < 0.22]
        self._physics(dt, world)
        self.anim.update(dt)

    def _ground(self, it, world):
        if it.face:
            self.facing = it.face
        elif it.mx:
            self.facing = 1 if it.mx > 0 else -1
        for a in sorted(it.actions):
            m = self.find_move(a, it)
            if m:
                self.controller.consume(a)
                self.start_move(m, world)
                return
            if a == "jump":
                self.controller.consume(a)
                ws = self.fdef.walk_speed
                self.vx, self.vy, self.vz = it.mx * ws[0], it.my * ws[1] * 0.5, self.fdef.jump_velocity
                self.air_attacked = False
                self.set_state("jump")
                world.sfx("jump")
                return
        ws = self.fdef.walk_speed
        self.vx, self.vy = it.mx * ws[0], it.my * ws[1]
        want = "walk" if (it.mx or it.my) else "idle"
        if self.state != want:
            self.set_state(want)

    def _attack(self, it, world):
        m = self.move
        if m.when == "ground":
            self.vx, self.vy = m.lunge * self.facing, 0
        if m.chain and self.anim.frame >= m.chain_from_frame and (self.move_hits or not m.chain_requires_hit):
            for a in sorted(it.actions):
                nm = self.find_move(a, it, chain_from=m)
                if nm:
                    self.controller.consume(a)
                    if it.mx:
                        self.facing = 1 if it.mx > 0 else -1
                    self.start_move(nm, world)
                    return
        if m.when == "ground" and self.anim.finished:
            self.move = None
            self.set_state("idle")

    def _physics(self, dt, world):
        self.x += self.vx * dt
        self.y += self.vy * dt
        if self.z > 0 or self.vz > 0:
            self.vz -= GRAVITY * dt
            self.z += self.vz * dt
            if self.z <= 0:
                self.z = self.vz = 0.0
                self._land(world)
        top, bottom = world.stage_def.floor
        self.y = min(max(self.y, top), bottom)
        world.clamp_x(self)

    def _land(self, world):
        if self.state in ("jump", "attack"):
            self.move = None
            self.vx = self.vy = 0
            self.set_state("idle")
        elif self.state == "knockdown":
            self.vx *= 0.4
            self.set_state("down", anim=False)
            world.sfx("land")
            world.effect("dust", self.x - self.facing * u(30), self.y, self.facing)
            world.shake = max(world.shake, 0.12)

    # ------------------------------------------------------------------ draw
    def draw(self, surf, cam_x, time):
        for x, y, z, anim, frame, facing, age in self.trail:  # dodge afterimages
            ghost = self.sprites.frame(anim, frame, facing).copy()
            ghost.fill((120, 200, 255, 0), special_flags=pygame.BLEND_RGBA_MAX)  # bluish tint
            ghost.set_alpha(int(110 * (1 - age / 0.22)))
            gx, gy = self.fdef.anchor
            if facing < 0:
                gx = self.fdef.frame_size[0] - gx
            surf.blit(ghost, (round(x - cam_x - gx), round(y - z - gy)))
        dodging = self.state == "dodge"
        if (self.state == "dead" or (self.invuln > 0 and not dodging)) and int(time * 20) % 2:
            return
        a = self.anim.anim
        ax, ay = self.fdef.anchor
        if self.facing < 0:
            ax = self.fdef.frame_size[0] - ax
        sx, sy = self.x - cam_x, self.y - self.z

        # Procedural motion: set on the animation ("motion"), or automatic when the
        # state's animation doesn't exist yet and another pose stands in for it.
        motion = a.motion
        if motion is None and self.anim.is_standin:
            motion = STANDIN_MOTION.get(self.state)
        lean, dx, dy = self._motion(motion)

        rise = 0
        if a.breathe and not motion:
            amp, period = a.breathe
            rise = round(amp * (0.5 - 0.5 * math.cos(2 * math.pi * self.anim.time / period)))
        name = self.anim_name(a.name)
        if rise:
            img = self.sprites.breathing(name, self.anim.frame, self.facing, rise)
        else:
            img = self.sprites.frame(name, self.anim.frame, self.facing)
        if self.flash > 0:  # white hit flash
            img = img.copy()
            img.fill((160, 160, 160, 0), special_flags=pygame.BLEND_RGBA_ADD)
        sx += dx * self.facing
        sy += dy
        if lean:
            # rotate around the feet; positive lean tips the head backwards (away from facing)
            deg = lean * self.facing
            rot = pygame.transform.rotate(img, deg)
            w, h = img.get_size()
            pivot = pygame.Vector2(ax - w / 2, ay - h / 2).rotate(-deg)
            px = rot.get_width() / 2 + pivot.x
            py = rot.get_height() / 2 + pivot.y
            surf.blit(rot, (round(sx - px), round(sy - py)))
        else:
            surf.blit(img, (round(sx - ax), round(sy - ay - rise)))

    def _motion(self, motion):
        """(lean degrees, forward px, down px) for a procedural motion."""
        t = self.state_time
        if motion == "bob":
            return 0, 0, -abs(math.sin(self.anim.time * math.pi * 3.2)) * u(4)
        if motion == "recoil":
            return 12, -u(4), 0
        if motion == "lunge" and self.move:
            f, (a0, a1) = self.anim.frame, self.move.active
            if f < a0:
                return 9, -u(3), 0       # wind up: lean back
            if f <= a1:
                return -14, u(10), 0     # strike: throw the body forward
            return -4, u(4), 0
        if motion == "fall":
            k = 1.0 if self.state in ("down", "dead") else min(1.0, 0.35 + t * 2.5)
            return 90 * k, 0, -u(16) * k  # tip over backwards and lie flat
        if motion == "rise":
            k = max(0.0, 1 - t / 0.5)
            return 90 * k, 0, -u(16) * k
        return 0, 0, 0

    def draw_debug(self, surf, cam_x):
        def show(r, col):
            pygame.draw.rect(surf, col, (round(r.x - cam_x), round(self.y + r.y), round(r.w), round(r.h)), 1)
        show(self.hurtbox(), (60, 140, 255))
        if self.attack_active:
            show(self.hitbox(), (255, 40, 40))
        sx = round(self.x - cam_x)
        pygame.draw.line(surf, (255, 220, 0), (sx - 3, round(self.y)), (sx + 3, round(self.y)))
        a = self.anim.anim
        if a.status != "approved" or self.anim.is_standin:
            # unfinished art is marked while debugging (F1): draft = not audited/approved yet
            tag = "STAND-IN" if self.anim.is_standin else "DRAFT"
            col = (255, 120, 60) if self.anim.is_standin else (255, 220, 0)
            top = round(self.y - self.z - self.fdef.hurtbox[3]) - 4
            pygame.draw.rect(surf, col, (sx - 1, top - 3, 3, 3))
            if not hasattr(Fighter, "_tag_font"):
                from .pixelfont import PixelFont
                Fighter._tag_font = PixelFont(1)
            surf.blit(Fighter._tag_font.render(f"{tag} {a.name}", False, col), (sx + 4, top - 6))
