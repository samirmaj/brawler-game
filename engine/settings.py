"""Global engine constants. Game-specific values live in content/*.json instead."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTENT = ROOT / "content"
GUIDES = ROOT / "art_guides"


def _resolution():
    try:
        w, h = json.loads((CONTENT / "game.json").read_text(encoding="utf-8")).get("resolution", [640, 360])
        return int(w), int(h)
    except (OSError, ValueError, TypeError):
        return 640, 360


# Native resolution, from content/game.json "resolution". Everything is drawn
# at this size and the window scales it up with crisp pixels:
# 1 art pixel = 1 game pixel. Changing it also needs the content's pixel values
# rescaled (tools/rescale_content.py) and the art re-imported (tools/rebuild_art.py).
WIDTH, HEIGHT = _resolution()

# The engine's built-in distances and speeds below are tuned at 360 px tall;
# U scales them to the real resolution (384x216 -> U = 0.6).
U = HEIGHT / 360


def u(v):
    """A built-in pixel value (tuned at 360 px tall) at this resolution."""
    return v * U


FPS = 60
GRAVITY = 1600.0 * U     # px / s^2, pulls "z" (jump height) back to 0
INPUT_BUFFER = 0.2       # seconds a button press is remembered (for combos)
MAX_ATTACKERS = 2        # enemies allowed to swing at the player at once
