"""Plays one animation at a time from a fighter's AnimDefs."""
from __future__ import annotations

# If a fighter doesn't define an animation, these are tried instead.
FALLBACKS = {
    "walk": "idle", "jump": "idle", "hurt": "idle", "knockdown": "hurt",
    "getup": "idle", "down": "knockdown", "dead": "knockdown",
}


class Animator:
    def __init__(self, anims: dict):
        self.anims = anims
        self.name = "idle"
        self.requested = "idle"   # what the state asked for; differs from name when it's a stand-in
        self.time = 0.0

    def resolve(self, name: str) -> str:
        seen = set()
        while name not in self.anims and name not in seen:
            seen.add(name)
            name = FALLBACKS.get(name, "idle")
        return name if name in self.anims else "idle"

    def play(self, name: str, restart: bool = True):
        self.requested = name
        name = self.resolve(name)
        if name == self.name and not restart:
            return
        self.name = name
        self.time = 0.0

    def update(self, dt: float):
        self.time += dt

    @property
    def is_standin(self) -> bool:
        """True when the requested animation doesn't exist and another one is shown instead."""
        return self.requested != self.name

    @property
    def anim(self):
        return self.anims[self.name]

    @property
    def frame(self) -> int:
        a = self.anim
        if a.durations:  # per-frame timing: walk the list of milliseconds
            total = sum(a.durations)
            ms = self.time * 1000
            ms = ms % total if a.loop else min(ms, total - 1e-6)
            for i, d in enumerate(a.durations):
                if ms < d:
                    return i
                ms -= d
            return a.frames - 1
        i = int(self.time * a.fps)
        return i % a.frames if a.loop else min(i, a.frames - 1)

    @property
    def length(self) -> float:
        """Seconds for one play-through."""
        a = self.anim
        return sum(a.durations) / 1000 if a.durations else a.frames / a.fps

    @property
    def finished(self) -> bool:
        return not self.anim.loop and self.time >= self.length

    def frame_start(self, index: int) -> float:
        """Time (s) at which frame `index` begins - used to jump to a frame."""
        a = self.anim
        if a.durations:
            return sum(a.durations[:index]) / 1000 + 0.0005
        return (index + 0.5) / a.fps
