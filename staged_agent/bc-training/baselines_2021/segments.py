"""
Which frames of a demonstration belong to which learned stage.

Indexing follows rendered.npz: observation i is what the player saw before
action i, and reward i is what action i earned. A segment is [start, end).

    chop          start of demo -> first crafting table (or wooden pickaxe)
                  Treechop has no inventory, so every frame counts.
    find_iron     first stone pickaxe -> iron (ore + ingots) reaches 3,
                  or the last iron gained if it never reaches 3
    find_diamond  first iron pickaxe -> the action that earned the diamond
"""

import numpy as np

STAGES = ("chop", "find_iron", "find_diamond")
SOURCES_FOR_STAGE = {
    "chop": ("treechop", "diamond", "ironpickaxe"),
    "find_iron": ("diamond", "ironpickaxe"),
    "find_diamond": ("diamond",),
}
DIAMOND_REWARD = 1024
MIN_FRAMES = 2


def _inventory(rendered, item):
    key = "observation$inventory$" + item
    return np.asarray(rendered[key]).reshape(-1) if key in rendered else None


def _first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def segment_bounds(rendered, stage):
    """(start, end) of this stage in one demo, or None if the demo has no such segment."""
    n = len(rendered["reward"])

    if stage == "chop":
        table = _inventory(rendered, "crafting_table")
        if table is None:                       # Treechop: no inventory, all chopping
            return (0, n) if n >= MIN_FRAMES else None
        pickaxe = _inventory(rendered, "wooden_pickaxe")
        ends = [i for i in (_first(table > 0), _first(pickaxe > 0) if pickaxe is not None else None)
                if i is not None]
        end = min(ends) if ends else n
        return (0, end) if end >= MIN_FRAMES else None

    if stage == "find_iron":
        stone_pickaxe = _inventory(rendered, "stone_pickaxe")
        ore = _inventory(rendered, "iron_ore")
        if stone_pickaxe is None or ore is None:
            return None
        start = _first(stone_pickaxe > 0)
        if start is None:
            return None
        ingot = _inventory(rendered, "iron_ingot")
        iron = ore + (ingot if ingot is not None else 0)
        reached = _first(iron[start:] >= 3)
        if reached is not None:
            end = start + reached
        else:
            gains = np.flatnonzero(np.diff(iron[start:]) > 0)
            if not len(gains):
                return None
            end = start + int(gains[-1]) + 1    # observation index that shows the last gain
        return (start, end) if end - start >= MIN_FRAMES else None

    if stage == "find_diamond":
        iron_pickaxe = _inventory(rendered, "iron_pickaxe")
        if iron_pickaxe is None:
            return None
        start = _first(iron_pickaxe > 0)
        if start is None:
            return None
        found = _first(np.asarray(rendered["reward"]).reshape(-1)[start:] >= DIAMOND_REWARD)
        if found is None:
            return None
        end = start + found + 1                 # include the action that earned the diamond
        return (start, end) if end - start >= MIN_FRAMES else None

    raise ValueError("unknown stage " + repr(stage))


# Frame stacks use frames t, t-4, t-8, ... (must match STACK_SPACING in env_components.py).
STACK_SPACING = 4


def stack_indices(positions, starts, n_frames, spacing=STACK_SPACING):
    """
    For each frame position, the positions of its stack, newest first: t, t-spacing,
    t-2*spacing, ... but never before the first frame of its demo (that frame is
    repeated instead, as the agent does at the start of a stage).
    """

    positions = np.asarray(positions).reshape(-1, 1)
    starts = np.asarray(starts).reshape(-1, 1)
    offsets = spacing * np.arange(n_frames).reshape(1, -1)
    return np.maximum(positions - offsets, starts)


def gather_stack(block, positions, starts, n_frames, spacing=STACK_SPACING):
    """
    Frames (N, H, W, 3 * n_frames): each frame's stack, newest first, joined on the
    color axis. With n_frames=1 this is just block[positions].
    """

    idx = stack_indices(positions, starts, n_frames, spacing)
    return np.concatenate([block[idx[:, k]] for k in range(n_frames)], axis=-1)


def steps_to_next_gain(rendered, stage, start, count):
    """
    For each of `count` frames starting at `start`, the number of steps until the
    human next gains the stage's target item, or -1 if they don't later in the
    segment. A gain by action k shows in observation k+1 (or, for the diamond,
    as reward k).

        chop          a log (Treechop has no inventory: its reward is +1 per log)
        find_iron     iron ore
        find_diamond  the diamond
    """

    reward = np.asarray(rendered["reward"]).reshape(-1)
    gained = np.zeros(count, dtype=bool)

    if stage == "find_diamond":
        gained[:] = reward[start:start + count] >= DIAMOND_REWARD
    else:
        item = "log" if stage == "chop" else "iron_ore"
        counts = _inventory(rendered, item)

        if counts is None:
            # Treechop: no inventory, +1 reward per log.
            gained[:] = reward[start:start + count] > 0
        else:
            after = counts[start + 1:start + count + 1]
            before = counts[start:start + len(after)]
            gained[:len(after)] = after > before

    steps = np.full(count, -1, dtype=np.int64)
    next_gain = -1

    for j in range(count - 1, -1, -1):
        if gained[j]:
            next_gain = j
        if next_gain >= 0:
            steps[j] = next_gain - j

    return steps
