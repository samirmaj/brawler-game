"""Image/sound loading with caching and graceful fallbacks.

Missing art never crashes the game: a generated placeholder is used instead and
a warning is printed once, so you can add art one animation at a time.
"""
from __future__ import annotations

from pathlib import Path

import pygame

from . import placeholder_art
from .settings import CONTENT


class Assets:
    def __init__(self):
        self.clear()

    def clear(self):
        self._images: dict[str, pygame.Surface | None] = {}
        self._sprites: dict[str, "SpriteSet"] = {}
        self._sounds: dict[str, pygame.mixer.Sound | None] = {}
        self._warned: set[str] = set()

    def warn(self, msg):
        if msg not in self._warned:
            self._warned.add(msg)
            print("[assets]", msg)

    def image(self, path: Path) -> pygame.Surface | None:
        key = str(path)
        if key not in self._images:
            if path.exists():
                img = pygame.image.load(str(path))
                self._images[key] = img.convert_alpha() if pygame.display.get_surface() else img
            else:
                self._images[key] = None
        return self._images[key]

    def content_image(self, rel: str | None, fallback=None) -> pygame.Surface | None:
        """Image by path inside content/ (e.g. 'ui/go.png'); fallback() builds a placeholder."""
        img = self.image(CONTENT / rel) if rel else None
        if img is None and fallback is not None:
            key = f"placeholder:{rel}"
            if key not in self._images:
                self._images[key] = fallback()
            img = self._images[key]
        return img

    def effect_frames(self, edef):
        key = f"effect:{edef.name}"
        if key not in self._sprites:
            fw, fh = edef.frame_size
            sheet = self.image(CONTENT / edef.file)
            if sheet is None:
                self.warn(f"effect '{edef.name}': '{edef.file}' missing - using placeholder")
                sheet = placeholder_art.render_effect(edef)
            frames = [sheet.subsurface((i * fw, 0, fw, fh)).copy()
                      for i in range(edef.frames) if (i + 1) * fw <= sheet.get_width() and fh <= sheet.get_height()]
            if len(frames) < edef.frames:
                self.warn(f"effect '{edef.name}': '{edef.file}' is {sheet.get_width()}x{sheet.get_height()}, "
                          f"expected {fw * edef.frames}x{fh}")
                frames += [frames[-1] if frames else pygame.Surface((fw, fh), pygame.SRCALPHA)] * (edef.frames - len(frames))
            self._sprites[key] = (frames, [pygame.transform.flip(f, True, False) for f in frames])
        return self._sprites[key]

    def shadow(self, width: int) -> pygame.Surface:
        key = f"shadow:{width}"
        if key not in self._images:
            w = max(4, width)
            h = max(2, w // 3)
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            for i in range(4):  # a few stacked ellipses = soft edge
                k = 1 - i * 0.18
                pygame.draw.ellipse(s, (0, 0, 0, 34), ((w - w * k) / 2, (h - h * k) / 2, w * k, h * k))
            self._images[key] = s
        return self._images[key]

    def sprite_set(self, fdef) -> "SpriteSet":
        if fdef.id not in self._sprites:
            self._sprites[fdef.id] = SpriteSet(self, fdef)
        return self._sprites[fdef.id]

    def sound(self, name: str | None):
        if not name or not pygame.mixer.get_init():
            return None
        if name not in self._sounds:
            snd = None
            for ext in (".wav", ".ogg", ".mp3"):
                p = CONTENT / "sfx" / (name + ext)
                if p.exists():
                    snd = pygame.mixer.Sound(str(p))
                    snd.set_volume(0.5)
                    break
            if snd is None:
                self.warn(f"sound '{name}' not found in content/sfx/")
            self._sounds[name] = snd
        return self._sounds[name]

    def play(self, name: str | None):
        snd = self.sound(name)
        if snd:
            snd.play()


class SpriteSet:
    """All frames of one fighter, pre-sliced and pre-flipped."""

    def __init__(self, assets: Assets, fdef):
        self.fdef = fdef
        self.right: dict[str, list[pygame.Surface]] = {}
        self.left: dict[str, list[pygame.Surface]] = {}
        fw, fh = fdef.frame_size
        for name, anim in fdef.animations.items():
            path = fdef.folder / anim.file
            sheet = assets.image(path)
            if sheet is None:
                assets.warn(f"{fdef.id}: '{anim.file}' missing - using placeholder")
                sheet = placeholder_art.render_strip(fdef, anim)
            frames = []
            for i in range(anim.frames):
                if (i + 1) * fw <= sheet.get_width() and fh <= sheet.get_height():
                    frames.append(sheet.subsurface((i * fw, 0, fw, fh)).copy())
            if len(frames) < anim.frames:
                # A single pose reused for a longer procedural animation is intentional, not an error.
                if not (anim.motion and len(frames) == 1):
                    assets.warn(f"{fdef.id}: '{anim.file}' is {sheet.get_width()}x{sheet.get_height()}, expected "
                                f"{fw * anim.frames}x{fh} ({anim.frames} frames of {fw}x{fh})")
                while len(frames) < anim.frames:
                    frames.append(frames[-1] if frames else pygame.Surface((fw, fh), pygame.SRCALPHA))
            self.right[name] = frames
            self.left[name] = [pygame.transform.flip(f, True, False) for f in frames]
        self.portrait = assets.image(fdef.folder / fdef.portrait) if fdef.portrait else None

    def frame(self, anim: str, index: int, facing: int) -> pygame.Surface:
        return (self.right if facing > 0 else self.left)[anim][index]

    def breathing(self, anim: str, index: int, facing: int, rise: int) -> pygame.Surface:
        """The frame with head and shoulders raised by `rise` px: the chest band is
        stretched, the legs and feet don't move. Returned surface is `rise` px taller."""
        key = (anim, index, facing, rise)
        cache = self.__dict__.setdefault("_breath", {})
        if key not in cache:
            base = self.frame(anim, index, facing)
            fw, fh = base.get_size()
            rect = base.get_bounding_rect()
            top, h = rect.top, max(1, rect.height)
            shoulders, waist = top + int(h * 0.28), top + int(h * 0.55)
            s = pygame.Surface((fw, fh + rise), pygame.SRCALPHA)
            s.blit(base, (0, 0), (0, 0, fw, shoulders))
            band = base.subsurface((0, shoulders, fw, waist - shoulders))
            s.blit(pygame.transform.scale(band, (fw, waist - shoulders + rise)), (0, shoulders))
            s.blit(base, (0, waist + rise), (0, waist, fw, fh - waist))
            cache[key] = s
        return cache[key]
