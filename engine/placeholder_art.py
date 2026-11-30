"""Procedural placeholder art.

Used two ways:
  * At runtime, when a PNG is missing, so the game always runs.
  * By tools/make_placeholders.py, which writes these as real PNGs that have
    exactly the right frame size and feet position - paint over them.
"""
from __future__ import annotations

import array
import math
import random
import wave
from pathlib import Path

import pygame

DEFAULT_COLORS = {
    "skin": [232, 178, 138],
    "hair": [58, 38, 30],
    "shirt": [196, 62, 58],
    "pants": [42, 52, 92],
    "shoes": [28, 26, 30],
    "outline": [18, 14, 22],
}

# ----------------------------------------------------------------------------- poses
# Angles in degrees: 0 = pointing down, 90 = forward (facing dir), 180 = up.
# Legs/arms are (upper angle, bend). Bend is added to get the lower segment.
BASE = dict(crouch=0, lean=0, fl=(14, -8), bl=(-12, -6), fa=(35, 100), ba=(15, 110),
            rot=0, shift=(0, 0), head=0)


def pose_for(anim: str, i: int, n: int) -> dict:
    p = dict(BASE)
    t = i / max(1, n)
    if anim == "walk":
        s = math.sin(t * 2 * math.pi)
        p.update(fl=(28 * s, -8 - 22 * max(0.0, -s)), bl=(-28 * s, -8 - 22 * max(0.0, s)),
                 fa=(35 - 25 * s, 95), ba=(15 + 25 * s, 95), lean=6, crouch=round(1 - abs(s)))
    elif anim == "jump":
        if t < 0.5:
            p.update(fl=(75, -105), bl=(25, -95), fa=(130, 40), ba=(-50, 70))
        else:
            p.update(fl=(55, -80), bl=(10, -60), fa=(100, 50), ba=(-30, 60))
    elif anim == "punch":
        if t < 0.25:
            p.update(fa=(25, 135), ba=(20, 120), lean=-4)
        elif t < 0.75:
            p.update(fa=(90, 0), ba=(5, 125), lean=10, fl=(22, -6))
        else:
            p.update(fa=(60, 70), lean=4)
    elif anim == "punch_finisher":
        if t < 0.2:
            p.update(crouch=4, ba=(-35, 70), fa=(40, 110), lean=-6)
        elif t < 0.7:
            p.update(fa=(160, 0), ba=(10, 120), lean=10, crouch=-2, fl=(25, -10))
        else:
            p.update(fa=(110, 50), lean=3)
    elif anim == "jump_kick":
        if t < 0.34:
            p.update(fl=(80, -110), bl=(20, -100), fa=(60, 80), ba=(-30, 60))
        else:
            p.update(fl=(98, -4), bl=(5, -110), lean=-18, fa=(-20, 60), ba=(-70, 40))
    elif anim == "hurt":
        p.update(lean=-22 - 6 * (i % 2), fa=(-30, 40), ba=(-60, 50), fl=(22, -6), bl=(-6, -10), head=-1)
    elif anim == "knockdown":
        # lying down: rotate around the feet, then slide right so the body stays in the frame
        r, sh = [(45, (10, 0)), (80, (24, -3)), (90, (26, -4))][min(int(t * 3), 2)]
        p.update(rot=r, shift=sh, fa=(150, 30), ba=(170, 20), fl=(10, -10), bl=(-5, -5))
    elif anim == "getup":
        if t < 0.34:
            p.update(rot=90, shift=(26, -4), fa=(150, 30), ba=(170, 20))
        elif t < 0.67:
            p.update(rot=35, shift=(8, 0), crouch=6, fl=(60, -100), bl=(-20, -60), fa=(80, 40))
        else:
            p.update(crouch=4, fl=(30, -50), bl=(-20, -30))
    else:  # idle and any animation without a custom pose
        p["crouch"] = (0, 1, 2, 1)[i % 4]
    return p


def _p(o, ang, ln):
    a = math.radians(ang)
    return (o[0] + math.sin(a) * ln, o[1] + math.cos(a) * ln)


def render_figure(surf, anchor, pose, colors, scale=1.0):
    c = {k: tuple(v) for k, v in {**DEFAULT_COLORS, **colors}.items()}
    out = c["outline"]
    s = scale
    # build the skeleton around (0,0) = feet, facing right
    hip = (0, (-24 + pose["crouch"]) * s)
    torso = 180 - pose["lean"]
    neck = _p(hip, torso, 18 * s)
    shoulder = _p(neck, torso + 180, 2 * s)
    head = _p(neck, torso + pose["head"] * 10, 8 * s)
    pts = {"hip": hip, "neck": neck, "head": head,
           "hair": _p(head, torso - 60, 2 * s), "face": _p(head, torso + 120, 2 * s), "eye": _p(head, torso + 95, 3.5 * s)}
    for side in ("f", "b"):
        th, kn = pose[side + "l"]
        pts[side + "knee"] = _p(hip, th, 12 * s)
        pts[side + "foot"] = _p(pts[side + "knee"], th + kn, 12 * s)
        pts[side + "toe"] = _p(pts[side + "foot"], th + kn + 90, 4 * s)
        sh, el = pose[side + "a"]
        pts[side + "elbow"] = _p(shoulder, sh, 10 * s)
        pts[side + "hand"] = _p(pts[side + "elbow"], sh + el, 9 * s)
    pts["shoulder"] = shoulder

    rot = math.radians(-pose["rot"])
    cr, sr = math.cos(rot), math.sin(rot)
    ax, ay = anchor
    dx, dy = pose["shift"]
    T = {k: (ax + v[0] * cr - v[1] * sr + dx * s, ay + v[0] * sr + v[1] * cr + dy * s) for k, v in pts.items()}

    def seg(a, b, col, w):
        w = max(2, round(w * s))
        for colr, ww in ((out, w + 2), (col, w)):
            pygame.draw.line(surf, colr, a, b, ww)
            pygame.draw.circle(surf, colr, a, ww / 2)
            pygame.draw.circle(surf, colr, b, ww / 2)

    def shade(col, k=0.72):
        return tuple(int(v * k) for v in col)

    def arm(side, k):
        seg(T["shoulder"], T[side + "elbow"], shade(c["shirt"], k), 4)
        seg(T[side + "elbow"], T[side + "hand"], shade(c["skin"], k), 3)
        pygame.draw.circle(surf, out, T[side + "hand"], 3.5 * s)
        pygame.draw.circle(surf, shade(c["skin"], k), T[side + "hand"], 2.5 * s)

    def leg(side, k):
        seg(T["hip"], T[side + "knee"], shade(c["pants"], k), 5)
        seg(T[side + "knee"], T[side + "foot"], shade(c["pants"], k), 4)
        seg(T[side + "foot"], T[side + "toe"], shade(c["shoes"], k), 3)

    arm("b", 0.7)
    leg("b", 0.7)
    seg(T["hip"], T["neck"], c["shirt"], 8)
    leg("f", 1.0)
    pygame.draw.circle(surf, out, T["head"], 7 * s)
    pygame.draw.circle(surf, c["hair"], T["head"], 6 * s)
    pygame.draw.circle(surf, c["skin"], T["face"], 4.5 * s)
    pygame.draw.circle(surf, c["hair"], T["hair"], 3.5 * s)
    surf.set_at((round(T["eye"][0]), round(T["eye"][1])), out)
    arm("f", 1.0)


def render_strip(fdef, anim) -> pygame.Surface:
    fw, fh = fdef.frame_size
    surf = pygame.Surface((fw * anim.frames, fh), pygame.SRCALPHA)
    colors = fdef.placeholder.get("colors", {})
    scale = fdef.placeholder.get("scale", 1.0)
    for i in range(anim.frames):
        pose = pose_for(anim.name, i, anim.frames)
        render_figure(surf, (i * fw + fdef.anchor[0], fdef.anchor[1]), pose, colors, scale)
    return surf


def render_guide(fdef, anim) -> pygame.Surface:
    """A reference strip for artists: frame borders, feet anchor, ground line,
    hurtbox (blue) and attack hitboxes (red) on the frames where they are live."""
    fw, fh = fdef.frame_size
    ax, ay = fdef.anchor
    surf = pygame.Surface((fw * anim.frames, fh), pygame.SRCALPHA)
    moves = [m for m in fdef.moves.values() if m.animation == anim.name]
    for i in range(anim.frames):
        ox = i * fw
        for y in range(0, fh, 8):
            for x in range(0, fw, 8):
                if (x // 8 + y // 8) % 2:
                    surf.fill((0, 0, 0, 22), (ox + x, y, 8, 8))
        pygame.draw.rect(surf, (255, 255, 255, 120), (ox, 0, fw, fh), 1)
        pygame.draw.line(surf, (0, 200, 0, 160), (ox, ay), (ox + fw - 1, ay))
        hx, hy, hw, hh = fdef.hurtbox
        pygame.draw.rect(surf, (60, 120, 255, 170), (ox + ax + hx, ay + hy, hw, hh), 1)
        for m in moves:
            if m.active[0] <= i <= m.active[1]:
                bx, by, bw, bh = m.hitbox
                pygame.draw.rect(surf, (255, 40, 40, 200), (ox + ax + bx, ay + by, bw, bh), 1)
        pygame.draw.line(surf, (255, 220, 0, 230), (ox + ax - 3, ay), (ox + ax + 3, ay))
        pygame.draw.line(surf, (255, 220, 0, 230), (ox + ax, ay - 3), (ox + ax, ay + 3))
    return surf


# ----------------------------------------------------------------------------- stages

def stage_layer(kind: str | None, length: float) -> pygame.Surface:
    """Drawn at 480x270 and scaled up to the game resolution."""
    from .settings import HEIGHT
    base = _stage_layer_base(kind)
    k = HEIGHT / 270
    return pygame.transform.scale(base, (round(base.get_width() * k), HEIGHT))


def _stage_layer_base(kind: str | None, w: int = 480, h: int = 270) -> pygame.Surface:
    rng = random.Random(kind or "x")
    if kind == "sky":
        surf = pygame.Surface((w, h))
        top, bot = (24, 18, 48), (178, 92, 92)
        for y in range(h):
            k = min(1, y / 170)
            surf.fill([int(top[j] + (bot[j] - top[j]) * k) for j in range(3)], (0, y, w, 1))
        pygame.draw.circle(surf, (250, 236, 200), (360, 46), 16)
        for _ in range(40):
            surf.set_at((rng.randrange(w), rng.randrange(90)), (220, 220, 255))
        return surf
    if kind == "buildings":
        bw = 640
        surf = pygame.Surface((bw, h), pygame.SRCALPHA)
        x = 0
        while x < bw:
            width = rng.randint(40, 90)
            top = rng.randint(30, 100)
            col = (rng.randint(34, 50), rng.randint(30, 44), rng.randint(56, 74))
            surf.fill(col, (x, top, width, h - top))
            for wy in range(top + 6, 150, 10):
                for wx in range(x + 5, x + width - 6, 9):
                    if rng.random() < 0.35:
                        surf.fill((240, 210, 120), (wx, wy, 4, 5))
            x += width + rng.randint(0, 6)
        return surf
    if kind == "street":
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        # storefront wall
        surf.fill((92, 70, 64), (0, 100, w, 80))
        for i in range(0, w, 120):
            surf.fill((60, 44, 44), (i + 10, 112, 70, 64))           # shutter
            for yy in range(116, 176, 5):
                surf.fill((78, 60, 58), (i + 12, yy, 66, 2))
            surf.fill((40, 120, 140), (i + 88, 120, 26, 34))         # window
            surf.fill((200, 60, 60), (i + 8, 104, 76, 6))            # sign
        surf.fill((70, 56, 52), (0, 176, w, 4))
        surf.fill((128, 124, 132), (0, 180, w, 32))                  # sidewalk
        for i in range(0, w, 32):
            surf.fill((110, 106, 114), (i, 180, 1, 32))
        surf.fill((176, 172, 160), (0, 210, w, 3))                   # curb
        surf.fill((58, 56, 64), (0, 213, w, h - 213))                # road
        for i in range(0, w, 60):
            surf.fill((210, 200, 120), (i + 10, 240, 30, 3))
        return surf
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    for y in range(0, h, 16):
        for x in range(0, w, 16):
            if (x // 16 + y // 16) % 2:
                surf.fill((255, 0, 255, 60), (x, y, 16, 16))
    return surf


# ----------------------------------------------------------------------------- effects & UI

def render_effect(edef) -> pygame.Surface:
    fw, fh = edef.frame_size
    n = edef.frames
    surf = pygame.Surface((fw * n, fh), pygame.SRCALPHA)
    rng = random.Random(edef.name)
    dust = "dust" in edef.name
    for i in range(n):
        t = (i + 1) / n
        if dust:
            ax, ay = edef.anchor or (fw // 2, fh // 2)
            for _ in range(7):
                ang = rng.uniform(math.pi, 2 * math.pi)
                d = (8 + rng.uniform(0, fw * 0.4)) * t
                x = i * fw + ax + math.cos(ang) * d * 1.4
                y = ay - 6 + math.sin(ang) * d * 0.4
                r = (fh * 0.22) * (1 - t * 0.5)
                pygame.draw.circle(surf, (200, 190, 175, int(200 * (1 - t) + 30)), (x, y), r)
        else:
            cx, cy = i * fw + fw / 2, fh / 2
            R = fw * 0.48 * (0.45 + 0.55 * t)
            fade = 1 - t * 0.6
            pts = []
            for k in range(16):
                a = k * math.pi / 8 + 0.2
                r = R if k % 2 == 0 else R * 0.38
                r *= rng.uniform(0.8, 1.1)
                pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
            if t < 0.9:
                pygame.draw.polygon(surf, (255, 150, 30, int(255 * fade)), pts)
                inner = [(cx + (x - cx) * 0.6, cy + (y - cy) * 0.6) for x, y in pts]
                pygame.draw.polygon(surf, (255, 240, 150, int(255 * fade)), inner)
            for _ in range(6):  # sparks flying out
                a = rng.uniform(0, 2 * math.pi)
                d = R * (0.9 + t)
                pygame.draw.line(surf, (255, 220, 120, int(255 * fade)),
                                 (cx + math.cos(a) * d * 0.7, cy + math.sin(a) * d * 0.7),
                                 (cx + math.cos(a) * d, cy + math.sin(a) * d), 2)
    return surf


def _bevel(surf, rect, base, light, dark, width=2):
    pygame.draw.rect(surf, base, rect)
    x, y, w, h = rect
    for i in range(width):
        pygame.draw.line(surf, light, (x + i, y + i), (x + w - 1 - i, y + i))
        pygame.draw.line(surf, light, (x + i, y + i), (x + i, y + h - 1 - i))
        pygame.draw.line(surf, dark, (x + i, y + h - 1 - i), (x + w - 1 - i, y + h - 1 - i))
        pygame.draw.line(surf, dark, (x + w - 1 - i, y + i), (x + w - 1 - i, y + h - 1 - i))


def _ui_k():
    from .settings import u
    return max(1, round(u(2)))  # bevel width in art pixels


def ui_portrait_frame() -> pygame.Surface:
    from .settings import u
    k = _ui_k()
    size = round(u(52))
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    _bevel(s, (0, 0, size, size), (70, 74, 84), (140, 146, 160), (30, 32, 38), k)
    b = max(2, round(u(4)))
    s.fill((0, 0, 0, 0), (b, b, size - 2 * b, size - 2 * b))  # transparent window for the portrait
    pygame.draw.rect(s, (16, 16, 20), (b - 1, b - 1, size - 2 * b + 2, size - 2 * b + 2), 1)
    return s


def ui_bar_frame() -> pygame.Surface:
    from .settings import u
    k = _ui_k()
    w, h = round(u(168)), max(6, round(u(16)))
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    _bevel(s, (0, 0, w, h), (60, 64, 74), (130, 136, 150), (24, 26, 30), k)
    b = max(2, round(u(4)))
    s.fill((0, 0, 0, 0), (b, b, w - 2 * b, h - 2 * b))
    return s


def ui_go_sign() -> pygame.Surface:
    from .settings import u
    w, h = round(u(76)), round(u(40))
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(s, (20, 18, 16), (0, 0, w, h))
    pygame.draw.rect(s, (240, 190, 40), (1, 1, w - 2, h - 2), 1)
    from .pixelfont import PixelFont
    font = PixelFont(max(1, round(u(3))))
    s.blit(font.render("GO", False, (250, 200, 40)), (round(u(8)), (h - font.size("GO")[1]) // 2))
    ax = round(u(46))
    pts = [(46, 16), (58, 16), (58, 10), (70, 20), (58, 30), (58, 24), (46, 24)]
    pygame.draw.polygon(s, (250, 200, 40), [(round(u(x)), round(u(y))) for x, y in pts])
    return s


# ----------------------------------------------------------------------------- sounds

def _write_wav(path: Path, samples, rate=22050):
    data = array.array("h", (int(max(-1.0, min(1.0, s)) * 26000) for s in samples))
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(data.tobytes())


def write_placeholder_sfx(folder: Path, force=False):
    folder.mkdir(parents=True, exist_ok=True)
    rate = 22050
    rng = random.Random(1)

    def gen(name, dur, fn):
        path = folder / f"{name}.wav"
        if path.exists() and not force:
            return
        _write_wav(path, [fn(i / rate) for i in range(int(dur * rate))], rate)

    gen("hit", 0.14, lambda t: rng.uniform(-1, 1) * math.exp(-t * 45) * 0.7 + math.sin(2 * math.pi * 95 * t) * math.exp(-t * 22))
    lp = [0.0]

    def whoosh(t):
        lp[0] += 0.12 * (rng.uniform(-1, 1) - lp[0])
        return lp[0] * 2.2 * math.sin(math.pi * t / 0.16)
    gen("whoosh", 0.16, whoosh)
    gen("jump", 0.12, lambda t: math.sin(2 * math.pi * (260 + 1800 * t) * t) * math.exp(-t * 18) * 0.4)
    gen("land", 0.12, lambda t: math.sin(2 * math.pi * 70 * t) * math.exp(-t * 30) * 0.9 + rng.uniform(-1, 1) * math.exp(-t * 60) * 0.3)
    gen("ko", 0.4, lambda t: (math.sin(2 * math.pi * (120 - 140 * t) * t) + rng.uniform(-1, 1) * 0.5) * math.exp(-t * 7) * 0.8)
