"""Loads and validates everything in content/.

The engine never hard-codes characters, moves, enemies or stages. Everything
comes from JSON files found by scanning these folders:

    content/game.json                     - title, player character, stage order, controls
    content/characters/<id>/fighter.json  - playable characters
    content/enemies/<id>/fighter.json     - enemies (same format + an "ai" block)
    content/stages/<id>/stage.json        - backgrounds, length, enemy waves

Folder name = id. Unknown keys raise an error with a "did you mean" hint, so a
typo in a JSON file is reported instead of silently ignored. Keys starting with
"_" (like "_comment") are ignored, so you can leave notes in the files.
"""
from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field, fields
from pathlib import Path

from .settings import CONTENT


class ContentError(Exception):
    pass


def load_json(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise ContentError(f"Missing file: {path}")
    except json.JSONDecodeError as e:
        raise ContentError(f"{path.relative_to(CONTENT.parent)}: invalid JSON, line {e.lineno} col {e.colno}: {e.msg}")


def _build(cls, data: dict, where: str, **extra):
    known = {f.name for f in fields(cls)}
    kwargs = dict(extra)
    for key, value in data.items():
        if key.startswith("_"):
            continue
        if key not in known:
            hint = difflib.get_close_matches(key, known, 1)
            msg = f"{where}: unknown key '{key}'"
            if hint:
                msg += f" (did you mean '{hint[0]}'?)"
            raise ContentError(msg)
        kwargs[key] = value
    try:
        return cls(**kwargs)
    except TypeError as e:
        raise ContentError(f"{where}: {e}")


# --------------------------------------------------------------------------- fighters

@dataclass
class AnimDef:
    name: str
    file: str                 # PNG strip, frames laid out left-to-right
    frames: int = 1
    fps: float = 10.0
    loop: bool = True
    breathe: list | None = None   # [pixels, seconds]: head and shoulders rise and fall, feet stay planted
    motion: str | None = None     # procedural movement on top of the frames: bob | lunge | recoil | fall | rise
    durations: list | None = None  # milliseconds per frame, e.g. [60, 120, 120, 80]; overrides fps
    status: str = "draft"          # draft | approved (tools/audit_sprites.py --approve, or A in the viewer)


@dataclass
class MoveDef:
    name: str
    animation: str
    input: str = "attack"          # button: attack | jump | special
    when: str = "ground"           # ground | air
    hold: str | None = None        # optional direction: forward | back | up | down
    damage: int = 5
    hitbox: list = field(default_factory=lambda: [17, -129, 50, 34])  # x, y, w, h from the feet, facing right
    active: list = field(default_factory=lambda: [1, 1])             # first, last frame the hitbox is live
    depth_range: float = 18        # how far apart on the floor (up/down) a hit still connects
    knockback: float = 110         # push speed on hit
    knockdown: bool = False        # True = sends the victim flying
    launch: float = 0              # upward speed when knocked down (0 = default)
    hitstun: float = 0.3           # seconds the victim is stunned
    hitstop: float = 0.05          # seconds the whole game freezes on hit (impact feel)
    lunge: float = 0               # forward speed while the move plays (ground moves)
    chain: list = field(default_factory=list)  # moves that can follow this one
    chain_from_frame: int = 1      # earliest frame where the next chained move can start
    chain_requires_hit: bool = False
    chain_only: bool = False       # only usable as a follow-up in a chain
    sfx: str | None = "whoosh"
    hit_sfx: str | None = "hit"
    hit_effect: str | None = None  # effect name from game.json; default hit / hit_big
    variants: dict = field(default_factory=dict)  # {animation: weight}: pick one at random each time


@dataclass
class AIDef:
    moves: list = field(default_factory=lambda: ["punch"])
    attack_range: float = 80       # horizontal distance at which it swings
    depth_tolerance: float = 10    # how lined-up on the floor it needs to be
    keep_distance: float = 180     # distance it hovers at while waiting to attack
    cooldown: list = field(default_factory=lambda: [0.9, 1.8])
    aggression: float = 0.7        # chance to attack when it gets the chance
    reaction: list = field(default_factory=lambda: [0.2, 0.5])  # seconds between decisions
    speed_scale: float = 0.8


@dataclass
class FighterDef:
    id: str
    folder: Path
    name: str = "Fighter"
    frame_size: list = field(default_factory=lambda: [192, 192])
    anchor: list = field(default_factory=lambda: [96, 184])  # the feet, inside a frame
    hp: int = 100
    walk_speed: list = field(default_factory=lambda: [170, 80])  # x, depth px/s
    jump_velocity: float = 640
    hurtbox: list = field(default_factory=lambda: [-24, -140, 48, 140])
    shadow: int = 60
    on_hit: str = "hurt"           # "hurt" = gets hit normally, "dodge" = dodges every hit, hp is an invincibility meter
    dodge_speed: float = 320       # how fast the dodge slides away from the attacker
    dodge_time: float = 0.3        # seconds the dodge lasts
    armor: bool = False            # True = hits don't interrupt its attacks (heavy enemies)
    score: int = 100
    portrait: str | None = None
    placeholder: dict = field(default_factory=dict)  # colors/scale for generated art
    sprite_import: dict = field(default_factory=dict)  # remembered settings for tools/import_sprites.py
    animations: dict = field(default_factory=dict)
    moves: dict = field(default_factory=dict)
    ai: AIDef | None = None


def load_fighter(folder: Path) -> FighterDef:
    folder = Path(folder).resolve()
    path = folder / "fighter.json"
    where = str(path.relative_to(CONTENT.parent))
    data = load_json(path)
    anims = data.pop("animations", {})
    moves = data.pop("moves", {})
    ai = data.pop("ai", None)
    fd = _build(FighterDef, data, where, id=folder.name, folder=folder)
    fd.animations = {n: _build(AnimDef, a, f"{where} animation '{n}'", name=n) for n, a in anims.items()}
    fd.moves = {n: _build(MoveDef, m, f"{where} move '{n}'", name=n) for n, m in moves.items()}
    fd.ai = _build(AIDef, ai, f"{where} ai") if ai is not None else None

    for a in fd.animations.values():
        if a.durations is not None and len(a.durations) != a.frames:
            raise ContentError(f"{where} animation '{a.name}': 'durations' has {len(a.durations)} values "
                               f"but the animation has {a.frames} frames")
        if a.motion not in (None, "bob", "lunge", "recoil", "fall", "rise"):
            raise ContentError(f"{where} animation '{a.name}': motion must be bob, lunge, recoil, fall or rise")
    if "idle" not in fd.animations:
        raise ContentError(f"{where}: every fighter needs an 'idle' animation")
    for m in fd.moves.values():
        w = f"{where} move '{m.name}'"
        if m.animation not in fd.animations:
            raise ContentError(f"{w}: animation '{m.animation}' is not defined in 'animations'")
        if m.when not in ("ground", "air"):
            raise ContentError(f"{w}: 'when' must be 'ground' or 'air'")
        if m.hold not in (None, "forward", "back", "up", "down"):
            raise ContentError(f"{w}: 'hold' must be forward/back/up/down")
        n = fd.animations[m.animation].frames
        if not (0 <= m.active[0] <= m.active[1] < n):
            raise ContentError(f"{w}: 'active' {m.active} is outside the animation's {n} frames (0..{n-1})")
        if fd.animations[m.animation].loop:
            raise ContentError(f"{w}: animation '{m.animation}' must have \"loop\": false")
        for v in m.variants:
            if v not in fd.animations:
                raise ContentError(f"{w}: variant animation '{v}' is not defined in 'animations'")
            if fd.animations[v].frames != n:
                raise ContentError(f"{w}: variant '{v}' has {fd.animations[v].frames} frames but "
                                   f"'{m.animation}' has {n} - variants must match so 'active' fits all of them")
        for c in m.chain:
            if c not in fd.moves:
                raise ContentError(f"{w}: chains into unknown move '{c}'")
    if fd.ai:
        for mv in fd.ai.moves:
            if mv not in fd.moves:
                raise ContentError(f"{where} ai: unknown move '{mv}'")
    return fd


# --------------------------------------------------------------------------- stages

@dataclass
class LayerDef:
    file: str
    parallax: float = 1.0     # 0 = fixed sky, 1 = moves with the floor, >1 = foreground
    x: float = 0
    y: float = 0
    repeat: bool = True       # tile horizontally (False = one long painting)
    front: bool = False       # draw in front of the fighters
    placeholder: str | None = None  # sky | buildings | street, for generated art


@dataclass
class SpawnDef:
    enemy: str
    side: str = "right"       # right | left (enters from off-screen)
    y: float | None = None    # floor position, None = random
    delay: float = 0.0        # seconds after the wave starts


@dataclass
class WaveDef:
    trigger_x: float
    spawns: list = field(default_factory=list)
    lock_camera: bool = True


@dataclass
class StageDef:
    id: str
    folder: Path
    name: str = "Stage"
    length: float = 3200
    floor: list = field(default_factory=lambda: [250, 352])  # walkable band (top, bottom)
    player_start: list = field(default_factory=lambda: [80, 300])
    layers: list = field(default_factory=list)
    waves: list = field(default_factory=list)
    music: str | None = None


def load_stage(folder: Path) -> StageDef:
    folder = Path(folder).resolve()
    path = folder / "stage.json"
    where = str(path.relative_to(CONTENT.parent))
    data = load_json(path)
    layers = data.pop("layers", [])
    waves = data.pop("waves", [])
    sd = _build(StageDef, data, where, id=folder.name, folder=folder)
    sd.layers = [_build(LayerDef, l, f"{where} layer {i}") for i, l in enumerate(layers)]
    sd.waves = []
    for i, w in enumerate(waves):
        spawns = w.pop("spawns", [])
        wd = _build(WaveDef, w, f"{where} wave {i}")
        wd.spawns = [_build(SpawnDef, s, f"{where} wave {i} spawn {j}") for j, s in enumerate(spawns)]
        sd.waves.append(wd)
    sd.waves.sort(key=lambda w: w.trigger_x)
    return sd


# --------------------------------------------------------------------------- game

@dataclass
class EffectDef:
    name: str
    file: str                       # path inside content/, e.g. effects/hit.png
    frames: int = 4
    fps: float = 24
    frame_size: list = field(default_factory=lambda: [96, 96])
    anchor: list | None = None      # point placed on the spot; default = frame center


@dataclass
class UIDef:
    font: str | None = None         # .ttf inside content/, e.g. ui/font.ttf (a pixel font looks best)
    font_size: int = 0            # 0 = automatic for the resolution
    title_size: int = 0
    portrait_frame: str = "ui/portrait_frame.png"
    bar_frame: str = "ui/bar_frame.png"
    go_sign: str = "ui/go.png"
    bar_inset: list = field(default_factory=lambda: _px(4, 4, 4, 4))  # left, top, right, bottom of the fill area inside bar_frame


@dataclass
class GameDef:
    title: str = "Beat 'em Up"
    resolution: list = field(default_factory=lambda: [640, 360])  # native size; read early by engine/settings.py
    player: str = "hero"
    lives: int = 3
    stages: list = field(default_factory=list)
    controls: dict = field(default_factory=dict)
    gamepad: dict = field(default_factory=dict)
    effects: dict = field(default_factory=dict)
    ui: UIDef = field(default_factory=UIDef)


def _px(*vals):
    from .settings import u
    return [2 * round(u(v) / 2) for v in vals]  # even sizes keep centres on whole pixels


DEFAULT_EFFECTS = {
    "hit": {"file": "effects/hit.png", "frames": 4, "fps": 24, "frame_size": _px(64, 64)},
    "hit_big": {"file": "effects/hit_big.png", "frames": 5, "fps": 22, "frame_size": _px(112, 112)},
    "dust": {"file": "effects/dust.png", "frames": 5, "fps": 14, "frame_size": _px(96, 48), "anchor": _px(48, 44)},
}


class Content:
    def __init__(self, game, fighters, stages):
        self.game: GameDef = game
        self.fighters: dict[str, FighterDef] = fighters
        self.stages: dict[str, StageDef] = stages
        self.effects: dict[str, EffectDef] = game.effects

    @classmethod
    def load(cls) -> "Content":
        data = load_json(CONTENT / "game.json")
        effects = {**DEFAULT_EFFECTS, **data.pop("effects", {})}
        ui = data.pop("ui", {})
        game = _build(GameDef, data, "content/game.json")
        game.effects = {n: _build(EffectDef, e, f"content/game.json effect '{n}'", name=n) for n, e in effects.items()}
        game.ui = _build(UIDef, ui, "content/game.json ui")
        fighters = {}
        for kind in ("characters", "enemies"):
            for folder in sorted((CONTENT / kind).glob("*/")):
                if (folder / "fighter.json").exists():
                    if folder.name in fighters:
                        raise ContentError(f"Two fighters are named '{folder.name}' - folder names must be unique")
                    fighters[folder.name] = load_fighter(folder)
        stages = {f.name: load_stage(f) for f in sorted((CONTENT / "stages").glob("*/")) if (f / "stage.json").exists()}
        for fd in fighters.values():
            for m in fd.moves.values():
                if m.hit_effect and m.hit_effect not in game.effects:
                    raise ContentError(f"{fd.id} move '{m.name}': hit_effect '{m.hit_effect}' is not in game.json 'effects'")

        if game.player not in fighters:
            raise ContentError(f"content/game.json: player '{game.player}' not found in content/characters/")
        if not game.stages:
            game.stages = list(stages)
        for s in game.stages:
            if s not in stages:
                raise ContentError(f"content/game.json: stage '{s}' not found in content/stages/")
            for w in stages[s].waves:
                for sp in w.spawns:
                    if sp.enemy not in fighters:
                        raise ContentError(f"stage '{s}': enemy '{sp.enemy}' not found in content/enemies/")
        return cls(game, fighters, stages)
