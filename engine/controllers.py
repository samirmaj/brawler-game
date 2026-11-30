"""Controllers turn "a brain" into an Intent. Fighters don't know whether a
human or the AI drives them - both produce the same Intent each frame."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import pygame

from .settings import INPUT_BUFFER, MAX_ATTACKERS, WIDTH, u

BUTTONS = ("attack", "jump", "special")


@dataclass
class Intent:
    mx: float = 0.0             # -1 left .. 1 right
    my: float = 0.0             # -1 up (into the screen) .. 1 down
    actions: set = field(default_factory=set)  # buffered button presses
    face: int = 0               # optional facing override (AI uses it)


class Controller:
    def think(self, fighter, world, dt) -> Intent:
        return Intent()

    def consume(self, action):
        pass


class PlayerController(Controller):
    DEFAULT_KEYS = {
        "left": ["left", "a"], "right": ["right", "d"], "up": ["up", "w"], "down": ["down", "s"],
        "attack": ["j", "z"], "jump": ["k", "x", "space"], "special": ["l", "c"],
    }
    DEFAULT_PAD = {"attack": 2, "jump": 0, "special": 3}

    def __init__(self, controls: dict, gamepad: dict):
        self.keys: dict[str, list[int]] = {}
        for action, names in {**self.DEFAULT_KEYS, **controls}.items():
            codes = []
            for n in names:
                try:
                    codes.append(pygame.key.key_code(n))
                except ValueError:
                    print(f"[controls] unknown key name '{n}' for '{action}'")
            self.keys[action] = codes
        self.pad_buttons = {**self.DEFAULT_PAD, **gamepad}
        self.buffer: dict[str, float] = {}
        self.joy = None
        if pygame.joystick.get_init() and pygame.joystick.get_count():
            self.joy = pygame.joystick.Joystick(0)

    def handle_event(self, e):
        if e.type == pygame.KEYDOWN:
            for action in BUTTONS:
                if e.key in self.keys.get(action, ()):
                    self.buffer[action] = INPUT_BUFFER
        elif e.type == pygame.JOYBUTTONDOWN:
            for action, b in self.pad_buttons.items():
                if e.button == b:
                    self.buffer[action] = INPUT_BUFFER
        elif e.type == pygame.JOYDEVICEADDED and self.joy is None:
            self.joy = pygame.joystick.Joystick(e.device_index)

    def think(self, fighter, world, dt):
        for k in list(self.buffer):
            self.buffer[k] -= dt
            if self.buffer[k] <= 0:
                del self.buffer[k]
        pressed = pygame.key.get_pressed()
        held = lambda a: any(pressed[c] for c in self.keys.get(a, ()))
        mx = held("right") - held("left")
        my = held("down") - held("up")
        if self.joy:
            try:
                ax, ay = self.joy.get_axis(0), self.joy.get_axis(1)
                mx = mx or (1 if ax > 0.4 else -1 if ax < -0.4 else 0)
                my = my or (1 if ay > 0.4 else -1 if ay < -0.4 else 0)
                if self.joy.get_numhats():
                    hx, hy = self.joy.get_hat(0)
                    mx, my = mx or hx, my or -hy
            except pygame.error:
                self.joy = None
        return Intent(mx, my, set(self.buffer))

    def consume(self, action):
        self.buffer.pop(action, None)


class AIController(Controller):
    """Simple but readable beat-'em-up AI: approach to a spot beside the player,
    hover at a distance while on cooldown, and take turns attacking."""

    def __init__(self, ai, rng: random.Random):
        self.ai = ai
        self.rng = rng
        self.timer = 0.0
        self.cool = rng.uniform(*ai.cooldown) * 0.6
        self.goal = None
        self.pause = False
        self.actions: set = set()

    def consume(self, action):
        self.actions.discard(action)

    def think(self, f, world, dt):
        ai, rng = self.ai, self.rng
        self.cool -= dt
        self.timer -= dt
        self.actions.clear()
        t = world.player
        if t is None or not t.targetable:
            return Intent()
        dx, dy = t.x - f.x, t.y - f.y
        face = 1 if dx > 0 else -1
        attackers = sum(1 for o in world.fighters if o.team == f.team and o.state == "attack")
        ready = self.cool <= 0 and attackers < MAX_ATTACKERS

        if self.timer <= 0 or self.goal is None:
            self.timer = rng.uniform(*ai.reaction)
            side = -1 if f.x < t.x else 1
            if ready:
                self.goal = (t.x + side * (ai.attack_range - 8), t.y + rng.uniform(-3, 3))
                self.pause = False
            else:
                self.goal = (t.x + side * ai.keep_distance * rng.uniform(0.8, 1.2), t.y + rng.uniform(-u(36), u(36)))
                self.pause = rng.random() < 0.3
            # Stay on screen: a spot outside the camera means switching to the player's other side.
            lo, hi = world.cam_x + u(50), world.cam_x + WIDTH - u(50)
            gx, gy = self.goal
            if not lo <= gx <= hi:
                gx = t.x - (gx - t.x)
            self.goal = (min(max(gx, lo), hi), gy)

        if ready and abs(dx) <= ai.attack_range and abs(dy) <= ai.depth_tolerance and f.can_act:
            self.cool = rng.uniform(*ai.cooldown)
            if rng.random() < ai.aggression:
                move = f.fdef.moves[rng.choice(ai.moves)]
                self.actions.add(move.input)
                return Intent(0, 0, set(self.actions), face)

        mx = my = 0.0
        if not self.pause:
            gx, gy = self.goal
            if abs(gx - f.x) > u(6):
                mx = 1 if gx > f.x else -1
            if abs(gy - f.y) > 3:
                my = 1 if gy > f.y else -1
        # don't stack on top of other enemies
        for o in world.fighters:
            if o is not f and o.team == f.team and abs(o.x - f.x) < u(40) and abs(o.y - f.y) < u(10):
                my = my or (1 if f.y >= o.y else -1)
        return Intent(mx * ai.speed_scale, my * ai.speed_scale, set(self.actions), face)
