"""One playable stage: background layers, camera, enemy waves, combat."""
from __future__ import annotations

import random

import pygame

from . import placeholder_art
from .controllers import AIController
from .content import AIDef
from .fighter import Fighter
from .settings import WIDTH, HEIGHT, u


class StageRenderer:
    def __init__(self, sd, assets):
        self.layers = []
        for ld in sd.layers:
            img = assets.image(sd.folder / ld.file)
            if img is None:
                assets.warn(f"stage {sd.id}: '{ld.file}' missing - using placeholder")
                img = placeholder_art.stage_layer(ld.placeholder, sd.length)
            self.layers.append((ld, img))

    def draw(self, surf, cam_x, front):
        for ld, img in self.layers:
            if ld.front != front:
                continue
            off = cam_x * ld.parallax - ld.x
            w = img.get_width()
            if ld.repeat:
                x = -(off % w)
                while x < WIDTH:
                    surf.blit(img, (round(x), ld.y))
                    x += w
            else:
                surf.blit(img, (round(-off), ld.y))


class Effect:
    """A one-shot sprite animation (hit spark, dust puff) placed in the stage."""

    def __init__(self, edef, frames, x, y, facing):
        self.edef, self.frames, self.x, self.y, self.facing, self.t = edef, frames, x, y, facing, 0.0

    @property
    def done(self):
        return self.t * self.edef.fps >= self.edef.frames

    def draw(self, surf, cam_x):
        i = min(int(self.t * self.edef.fps), self.edef.frames - 1)
        img = self.frames[0 if self.facing > 0 else 1][i]
        fw, fh = self.edef.frame_size
        ax, ay = self.edef.anchor or (fw // 2, fh // 2)
        if self.facing < 0:
            ax = fw - ax
        surf.blit(img, (round(self.x - cam_x - ax), round(self.y - ay)))

class World:
    def __init__(self, content, assets, stage_id, controller, lives, score):
        self.content = content
        self.assets = assets
        self.stage_def = sd = content.stages[stage_id]
        self.stage = StageRenderer(sd, assets)
        self.rng = random.Random()
        self.fighters: list[Fighter] = []
        self.effects: list[Effect] = []
        self.controller = controller
        self.lives, self.score = lives, score
        self.cam_x = 0.0
        self.lock = None
        self.wave_i = 0
        self.wave_live = False
        self.pending = []
        self.wave_members = []
        self.hitstop = self.shake = self.go_timer = 0.0
        self.time = 0.0
        self.target = None            # enemy shown on the HUD
        self.target_timer = 0.0
        self.status = "playing"       # playing | gameover | clear
        self.player = self.spawn(content.game.player, *sd.player_start, team="player", controller=controller)
        if "intro" in self.player.fdef.animations:
            self.player.set_state("intro")

    def spawn(self, fid, x, y, team="enemy", controller=None):
        fdef = self.content.fighters[fid]
        if controller is None:
            controller = AIController(fdef.ai or AIDef(), self.rng)
        f = Fighter(fdef, self.assets.sprite_set(fdef), x, y, team, controller)
        self.fighters.append(f)
        return f

    def sfx(self, name):
        self.assets.play(name)

    def effect(self, name, x, y, facing=1):
        """Spawn a one-shot effect at stage x / screen-space y (e.g. a fighter's feet)."""
        edef = self.content.effects.get(name)
        if edef is None:
            self.assets.warn(f"effect '{name}' is not defined in content/game.json 'effects'")
            return
        self.effects.append(Effect(edef, self.assets.effect_frames(edef), x, y, facing))

    def clamp_x(self, f):
        if f is self.player:
            f.x = min(max(f.x, self.cam_x + u(30)), self.cam_x + WIDTH - u(30))
        else:
            f.x = min(max(f.x, -u(200)), self.stage_def.length + u(200))

    # ------------------------------------------------------------------ update
    def update(self, dt):
        self.time += dt
        self.shake = max(0.0, self.shake - dt)
        for e in self.effects:
            e.t += dt
        self.effects = [e for e in self.effects if not e.done]
        if self.hitstop > 0:
            self.hitstop -= dt
            return
        self.go_timer = max(0.0, self.go_timer - dt)
        self.target_timer = max(0.0, self.target_timer - dt)

        self._waves(dt)
        for f in list(self.fighters):
            f.update(dt, self)
        self._combat()
        self.fighters = [f for f in self.fighters if not f.remove]
        if self.player.remove:
            self._player_died()
        self._camera(dt)

        sd = self.stage_def
        if (self.status == "playing" and self.wave_i >= len(sd.waves) and not self.wave_live
                and self.player.x >= sd.length - u(80)):
            self.status = "clear"

    def _player_died(self):
        if self.lives > 0:
            self.lives -= 1
            p = self.spawn(self.content.game.player, self.cam_x + u(140), self.player.y, "player", self.controller)
            p.z, p.invuln = u(260), 2.5
            p.set_state("jump")
            p.air_attacked = True
            self.player = p
        else:
            self.status = "gameover"
            self.player.remove = False  # keep it around so the AI has something to look at

    def _waves(self, dt):
        waves = self.stage_def.waves
        if not self.wave_live and self.wave_i < len(waves) and self.player.x >= waves[self.wave_i].trigger_x:
            w = waves[self.wave_i]
            self.wave_live = True
            self.pending = [[s.delay, s] for s in w.spawns]
            self.wave_members = []
            if w.lock_camera:
                self.lock = self._cam_target()
        if not self.wave_live:
            return
        cam = self.lock if self.lock is not None else self.cam_x
        top, bottom = self.stage_def.floor
        for p in self.pending:
            p[0] -= dt
            if p[0] <= 0:
                s = p[1]
                x = cam + WIDTH + u(80) if s.side == "right" else cam - u(80)
                y = s.y if s.y is not None else self.rng.uniform(top + 6, bottom - 6)
                e = self.spawn(s.enemy, x, y)
                e.facing = -1 if s.side == "right" else 1
                self.wave_members.append(e)
        self.pending = [p for p in self.pending if p[0] > 0]
        if not self.pending and all(m.remove or m.hp <= 0 for m in self.wave_members):
            self.wave_live = False
            self.wave_i += 1
            self.lock = None
            self.go_timer = 3.0

    def _combat(self):
        for a in self.fighters:
            if not a.attack_active:
                continue
            hb = a.hitbox()
            for b in self.fighters:
                if b is a or b.team == a.team or b in a.move_hits:
                    continue
                if abs(a.y - b.y) > a.move.depth_range or not hb.colliderect(b.hurtbox()):
                    continue
                m = a.move
                result = b.take_hit(a, m, self)
                if not result:
                    continue
                a.move_hits.add(b)
                if result == "dodge":
                    continue  # a clean whiff: no spark, no freeze-frame
                if b.team == "player" and b.state == "dead":
                    self.sfx("ko")
                overlap = hb.clip(b.hurtbox())
                fx = m.hit_effect or ("hit_big" if m.knockdown else "hit")
                self.effect(fx, overlap.centerx, b.y + overlap.centery, a.facing)
                self.hitstop = max(self.hitstop, m.hitstop)
                self.shake = max(self.shake, 0.08 if not m.knockdown else 0.15)
                self.sfx(m.hit_sfx)
                if b.team != "player":
                    self.target, self.target_timer = b, 2.5
                    if b.hp <= 0:
                        self.score += b.fdef.score
                        self.sfx("ko")
                        a.happy = 2.5   # a knockout earns a smile

    def _cam_target(self):
        return min(max(self.player.x - WIDTH * 0.4, 0), self.stage_def.length - WIDTH)

    def _camera(self, dt):
        target = self._cam_target() if self.lock is None else self.lock
        if target > self.cam_x or self.lock is not None:  # classic: the camera never scrolls back
            self.cam_x += (target - self.cam_x) * min(1.0, dt * 6)

    # ------------------------------------------------------------------ draw
    def draw(self, surf, debug=False):
        cam = self.cam_x
        if self.shake > 0:
            cam += self.rng.uniform(-2, 2)
        cam = round(cam)
        self.stage.draw(surf, cam, front=False)
        order = sorted(self.fighters, key=lambda f: f.y)
        for f in order:
            k = max(0.4, 1 - f.z / u(400))
            sh = self.assets.shadow(round(f.fdef.shadow * k))
            surf.blit(sh, (round(f.x - cam - sh.get_width() / 2), round(f.y - sh.get_height() / 2)))
        for f in order:
            f.draw(surf, cam, self.time)
        for e in self.effects:
            e.draw(surf, cam)
        self.stage.draw(surf, cam, front=True)
        if debug:
            top, bottom = self.stage_def.floor
            pygame.draw.line(surf, (0, 255, 0), (0, top), (WIDTH, top))
            pygame.draw.line(surf, (0, 255, 0), (0, bottom), (WIDTH, bottom))
            for f in order:
                f.draw_debug(surf, cam)
