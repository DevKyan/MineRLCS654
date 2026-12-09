"""
Pull the frames just before each human diamond out of the find_diamond BC cache,
to see what diamond ore looks like in the agent's 64x64 view and to tune a
diamond-ore detector on them.

    python scripts/dump_diamond_frames.py [CACHE_DIR] [OUT_PREFIX]

CACHE_DIR defaults to $MINERL_DATA_ROOT/bc_cache/find_diamond/diamond
(~/minerl-data/... if MINERL_DATA_ROOT is unset). Writes, next to OUT_PREFIX
(default: diamond_frames in the current folder):

    diamond_frames.npz   pos: frames k steps before each diamond (k in OFFSETS),
                         pos_steps: k for each, pos_demo: which diamond (0..);
                         neg: frames from far from any diamond (no diamond ahead,
                         or more than FAR steps ahead), for false alarms
    diamond_frames.png   one row per diamond, one column per k, frames shown x2

Reads only; the cache is opened read-only (memory-mapped).
"""

import os
import sys
from pathlib import Path

import numpy as np

OFFSETS = (0, 3, 8, 15, 25, 40, 80)   # steps before the diamond
FAR = 400                             # negatives: no diamond within this many steps
N_NEG = 600
SCALE = 2


def main():
    root = Path(os.environ.get("MINERL_DATA_ROOT", Path.home() / "minerl-data"))
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "bc_cache" / "find_diamond" / "diamond"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("diamond_frames")

    pov = np.load(cache / "pov.npy", mmap_mode="r")
    steps = np.load(cache / "steps_to_gain.npy")
    print("{}: {:,} frames".format(cache, len(steps)))

    gains = np.flatnonzero(steps == 0)
    print("{} diamonds (frames where the human's swing broke the ore)".format(len(gains)))

    pos, pos_steps, pos_demo = [], [], []
    grid = np.zeros((len(gains), len(OFFSETS), 64, 64, 3), dtype=np.uint8)
    for d, g in enumerate(gains):
        for c, k in enumerate(OFFSETS):
            i = g - k
            # Same demo and same diamond only: the countdown must read exactly k there.
            if i >= 0 and steps[i] == k:
                frame = np.asarray(pov[i])
                pos.append(frame)
                pos_steps.append(k)
                pos_demo.append(d)
                grid[d, c] = frame

    far = np.flatnonzero((steps == -1) | (steps > FAR))
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(far, size=min(N_NEG, len(far)), replace=False))
    neg = np.stack([np.asarray(pov[i]) for i in pick])

    np.savez_compressed(str(out) + ".npz", pos=np.stack(pos), pos_steps=np.array(pos_steps),
                        pos_demo=np.array(pos_demo), neg=neg, offsets=np.array(OFFSETS))
    print("wrote {}.npz: {} frames before a diamond, {} far from one".format(out, len(pos), len(neg)))

    # Contact sheet: a row per diamond, a column per offset (missing = black).
    sheet = grid.transpose(0, 2, 1, 3, 4).reshape(len(gains) * 64, len(OFFSETS) * 64, 3)
    sheet = sheet.repeat(SCALE, axis=0).repeat(SCALE, axis=1)
    from PIL import Image
    Image.fromarray(sheet).save(str(out) + ".png")
    print("wrote {}.png: {} rows (diamonds) x {} columns (steps before: {})".format(
        out, len(gains), len(OFFSETS), ", ".join(map(str, OFFSETS))))


if __name__ == "__main__":
    main()
