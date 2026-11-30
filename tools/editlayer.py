"""Hand edits that survive re-imports and rebuilds.

Every import keeps its untouched result in <fighter>/_import/<animation>.png.
Your hand edits are whatever differs between that and the animation's PNG,
whether you made them in the viewer (E), with a nudge, or in another art
program. They are stored in <fighter>/edits/<animation>.png and painted back
on top after every new import of that animation:

    alpha 255  this pixel was painted (its colour)
    alpha 1    this pixel was erased
    alpha 0    not edited

Edits are kept per frame position. If an animation is re-imported with
different frames or alignment, they stay where they were painted, so check
the frames afterwards (the importer warns when the art under them changed).
"""
from pathlib import Path

import numpy as np
from PIL import Image

IMPORT_DIR = "_import"
EDITS_DIR = "edits"


def pristine_path(folder: Path, file: str) -> Path:
    return folder / IMPORT_DIR / file


def edits_path(folder: Path, file: str) -> Path:
    return folder / EDITS_DIR / file


def _load(p: Path):
    return np.asarray(Image.open(p).convert("RGBA")).copy() if p.exists() else None


def _fit(a: np.ndarray, shape) -> np.ndarray:
    """Pad/crop a to shape (H, W, 4), top-left aligned."""
    out = np.zeros(shape, np.uint8)
    h, w = min(a.shape[0], shape[0]), min(a.shape[1], shape[1])
    out[:h, :w] = a[:h, :w]
    return out


def diff(final: np.ndarray, pristine: np.ndarray) -> np.ndarray:
    """The edit layer: where final differs from the import."""
    pristine = _fit(pristine, final.shape)
    e = np.zeros_like(final)
    fa, pa = final[..., 3] > 0, pristine[..., 3] > 0
    changed = (fa != pa) | (fa & (np.abs(final[..., :3].astype(int) - pristine[..., :3]).sum(-1) > 0))
    painted = changed & fa
    erased = changed & ~fa
    e[painted, :3] = final[painted, :3]
    e[painted, 3] = 255
    e[erased, 3] = 1
    return e


def apply(base: np.ndarray, edits: np.ndarray) -> np.ndarray:
    edits = _fit(edits, base.shape)
    out = base.copy()
    painted = edits[..., 3] == 255
    erased = edits[..., 3] == 1
    out[painted] = edits[painted]
    out[painted, 3] = 255
    out[erased] = 0
    return out


def count(edits: np.ndarray) -> int:
    return int((edits[..., 3] > 0).sum())


def capture(folder: Path, file: str) -> np.ndarray | None:
    """Work out the current hand edits of an animation and store them.
    Returns the edit layer (or None when there's nothing to compare yet)."""
    final = _load(folder / file)
    pristine = _load(pristine_path(folder, file))
    ep = edits_path(folder, file)
    if final is None:
        return None
    if pristine is None:
        return _load(ep)            # no import copy yet: keep what was stored before
    e = diff(final, pristine)
    stored = _load(ep)
    if stored is not None:
        # an edit that happens to equal the art under it is invisible to diff(); keep it while
        # the final image still shows it, so a later patch or re-import can't wipe it
        stored = _fit(stored, final.shape)
        none = e[..., 3] == 0
        kept_paint = none & (stored[..., 3] == 255) & (final[..., 3] > 0) & \
            (final[..., :3] == stored[..., :3]).all(-1)
        kept_erase = none & (stored[..., 3] == 1) & (final[..., 3] == 0)
        e[kept_paint] = stored[kept_paint]
        e[kept_erase] = stored[kept_erase]
    if count(e):
        ep.parent.mkdir(exist_ok=True)
        Image.fromarray(e, "RGBA").save(ep)
    elif ep.exists():
        ep.unlink()                 # every edit was undone
    return e if count(e) else None


def after_import(folder: Path, file: str, new_import: np.ndarray, edits: np.ndarray | None):
    """Store the new import as the pristine copy and return the final image
    (import + hand edits) plus a note for the user, or None."""
    pp = pristine_path(folder, file)
    old = _load(pp)
    # off-colour rules (color_rules.json) clean every import, patch and lock the same way,
    # here, where they all pass through
    import color_rules
    rules = color_rules.load(folder)
    rule_note = None
    if rules and rules.get("rules"):
        new_import = np.ascontiguousarray(new_import).copy()
        n_rc = color_rules.apply_rules(new_import, rules)
        rule_note = f"color rules: {n_rc} off-colour px replaced"
        print(rule_note)
    pp.parent.mkdir(exist_ok=True)
    Image.fromarray(new_import, "RGBA").save(pp)
    if edits is None or not count(edits):
        return new_import, None
    final = apply(new_import, edits)
    note = f"re-applied {count(edits)} hand-edited px from {EDITS_DIR}/{file}"
    if old is not None:
        under = _fit(edits, new_import.shape)[..., 3] > 0
        ring = under.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ring |= np.roll(under, (dy, dx), (0, 1))
        old_f = _fit(old, new_import.shape)
        moved = ring & (np.abs(old_f.astype(int) - new_import).sum(-1) > 0)
        if moved.sum() > 0.25 * ring.sum():
            note += " - !! the imported art around them changed, check those frames in the viewer"
    return final, note
