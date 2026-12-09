"""
Macro actions for find_iron: short open-loop sequences of the 7 primitive actions
in env_components.ActionShaping.

    primitive   0 attack   1 forward   2 forward+jump
                3 camera up 10   4 camera down 10   5 turn right 10   6 turn left 10

    macro            what it does (from a level camera)
    tunnel_fwd_1     mine the head block and the feet block ahead, walk 1 block
    tunnel_fwd_4     tunnel_fwd_1 four times
    turn_left_90     turn left 90 degrees
    turn_right_90    turn right 90 degrees
    stair_down       mine head, feet and the block under the feet ahead, walk and drop 1
    stair_up         mine head, the block above it ahead and the block above the agent,
                     then jump forward onto the block ahead

Every macro first levels the camera (pitch 0, tracked by ActionShaping.pitch) and ends
level. Attack is held on every primitive by ActionShaping.always_attack, except while
looking more than ATTACK_UP_LIMIT degrees up; the mining windows use primitive 0, which
always attacks (stair_up needs that to clear the block above the agent).

Hazard guard: before each primitive of a forward-moving macro, hazard(pov) looks for
water (blue) or lava (orange) in the centre of the view. On a hazard the macro is cut
short and the camera re-leveled. If a macro is cut short before its first primitive,
turn_right_90 runs instead (turns are never cut short: turning is how the agent gets
away), so a macro always takes at least one step.

Only numpy is needed here, so the tests can import this module without MineRL.
"""

import numpy as np

# Primitive actions (indices into ActionShaping's action list).
ATTACK = 0
FORWARD = 1
JUMP_FORWARD = 2
CAM_UP = 3        # camera [-10, 0]
CAM_DOWN = 4      # camera [+10, 0]
TURN_RIGHT = 5    # camera [0, +10]
TURN_LEFT = 6     # camera [0, -10]

CAMERA_STEP = 10

# Steps of attack per block. A stone pickaxe breaks stone in about 12 ticks, dirt in
# about 15 and iron or coal ore in about 23. Calibrated in the probe run.
MINE_TICKS = 24

# Steps of walking to move one block (4.3 blocks/s at 20 steps/s, plus slack).
WALK_TICKS = 5

# Camera angles (degrees below level) used for the block ahead at foot level.
# 40: hits the feet block ahead; once it is gone, the ray reaches the feet block two
#     ahead rather than the floor, so tunnelling does not dig a hole.
# 60: hits the feet block ahead and, once it is gone, the block under it.
FEET_PITCH = 40
STAIR_DOWN_PITCH = 60
# Degrees above level for the block above the head block ahead.
HEAD_UP_PITCH = 50

MACRO_NAMES = (
    "tunnel_fwd_1",
    "tunnel_fwd_4",
    "turn_left_90",
    "turn_right_90",
    "stair_down",
    "stair_up",
)
N_MACROS = len(MACRO_NAMES)
TUNNEL_FWD_1, TUNNEL_FWD_4, TURN_LEFT_90, TURN_RIGHT_90, STAIR_DOWN, STAIR_UP = range(N_MACROS)

# Macros the hazard guard may cut short (everything that moves forward).
GUARDED = (TUNNEL_FWD_1, TUNNEL_FWD_4, STAIR_DOWN, STAIR_UP)

# The macro run when a guarded macro is cut short before its first primitive.
HAZARD_FALLBACK = TURN_RIGHT_90


# ------------------------------------------------------------------ expansion

def _pitch_to(pitch, target):
    """
    Primitives that move the camera from `pitch` to `target` (both multiples of 10),
    and the pitch afterwards.
    """

    steps = int(round((target - pitch) / CAMERA_STEP))
    if steps >= 0:
        return [CAM_DOWN] * steps, pitch + steps * CAMERA_STEP
    return [CAM_UP] * (-steps), pitch + steps * CAMERA_STEP


def _tunnel_one():
    """
    One block of 2-high tunnel, from level to level.
    """

    down = FEET_PITCH // CAMERA_STEP
    return ([ATTACK] * MINE_TICKS
            + [CAM_DOWN] * down + [ATTACK] * MINE_TICKS + [CAM_UP] * down
            + [FORWARD] * WALK_TICKS)


def _body(macro):
    """
    The primitives of a macro, starting and ending with the camera level.
    """

    if macro == TUNNEL_FWD_1:
        return _tunnel_one()

    if macro == TUNNEL_FWD_4:
        return _tunnel_one() * 4

    if macro == TURN_LEFT_90:
        return [TURN_LEFT] * 9

    if macro == TURN_RIGHT_90:
        return [TURN_RIGHT] * 9

    if macro == STAIR_DOWN:
        down = STAIR_DOWN_PITCH // CAMERA_STEP
        return ([ATTACK] * MINE_TICKS
                + [CAM_DOWN] * down + [ATTACK] * (2 * MINE_TICKS) + [CAM_UP] * down
                + [FORWARD] * (WALK_TICKS + 3))

    if macro == STAIR_UP:
        up = HEAD_UP_PITCH // CAMERA_STEP
        rest_up = 9 - up
        return ([ATTACK] * MINE_TICKS
                + [CAM_UP] * up + [ATTACK] * MINE_TICKS
                + [CAM_UP] * rest_up + [ATTACK] * MINE_TICKS      # straight up
                + [CAM_DOWN] * 9
                + [JUMP_FORWARD] * (WALK_TICKS + 1))

    raise ValueError("unknown macro {!r}".format(macro))


def expand(macro, pitch=0.0):
    """
    Full primitive list for `macro` when the camera is at `pitch`: level first, then
    the macro body.
    """

    level, _ = _pitch_to(_snap(pitch), 0)
    return level + _body(macro)


def _snap(pitch):
    return CAMERA_STEP * int(round(float(pitch) / CAMERA_STEP))


def simulate_pitch(primitives, pitch=0.0):
    """
    The pitch after `primitives`, capped at +/-90 like ActionShaping.
    """

    for p in primitives:
        if p == CAM_UP:
            pitch = max(-90.0, pitch - CAMERA_STEP)
        elif p == CAM_DOWN:
            pitch = min(90.0, pitch + CAMERA_STEP)
    return pitch


# ------------------------------------------------------------------ hazard guard

# Centre of the 64x64 view that is checked.
HAZARD_BOX = (slice(16, 48), slice(16, 48))
WATER_FRACTION = 0.15
LAVA_FRACTION = 0.05


def hazard(pov):
    """
    "water", "lava" or None for an HxWx3 uint8 RGB frame.

    Checked on 120 ObtainDiamond demos (every 10th frame): the lava test fired only
    on lava; the water test fires on water and, rarely, on night sky (surface only).
    A false alarm only cuts a macro short.
    """

    centre = np.asarray(pov)[HAZARD_BOX].astype(np.int16)
    r, g, b = centre[..., 0], centre[..., 1], centre[..., 2]

    lava = (r > 180) & (g > 60) & (g < 180) & (b < 80) & (r > g + 50)
    if lava.mean() > LAVA_FRACTION:
        return "lava"

    if water_fraction(pov) > WATER_FRACTION:
        return "water"

    return None


def water_fraction(pov):
    """
    Fraction of the centre box that is deep blue (the hazard guard's water test; also
    used by controllers_water.WaterSafeController on its first look down).
    """

    centre = np.asarray(pov)[HAZARD_BOX].astype(np.int16)
    r, g, b = centre[..., 0], centre[..., 1], centre[..., 2]
    # Deep blue only: a looser "blue" test also fires on daytime sky.
    water = (b > 90) & (r < 90) & (g < 110) & (b > 1.6 * g) & (b > 2 * r)
    return float(water.mean())


# ------------------------------------------------------------------ executor

class MacroExecutor:
    """
    Hands out the primitives of one macro, one per call, applying the hazard guard.

        executor.start(macro, pitch)
        while True:
            primitive = executor.next(pov, pitch)
            if primitive is None: break
            ... step the environment with primitive ...

    After the macro ends: executor.macro is the macro that actually ran (the fallback
    turn if the chosen one was cut short at once), executor.aborted is the hazard
    that cut it short (or None), executor.steps the primitives handed out, and
    executor.completed is True only if the chosen macro ran to its last primitive
    (not cut short by a hazard, not replaced by the fallback turn, not cancelled).
    """

    def __init__(self, guard=True):
        self.guard = guard
        self.macro = None
        self.chosen = None
        self.aborted = None
        self.steps = 0
        self.finished = False
        self._queue = []
        self._leveling = False

    @property
    def running(self):
        return bool(self._queue)

    @property
    def completed(self):
        return self.finished and self.aborted is None and self.macro == self.chosen

    def start(self, macro, pitch=0.0):
        self.chosen = macro
        self.macro = macro
        self.aborted = None
        self.steps = 0
        self.finished = False
        self._leveling = False
        self._queue = list(expand(macro, pitch))

    def next(self, pov, pitch):
        """
        The next primitive, or None when the macro is over.
        """

        if not self._queue:
            self.finished = True        # ran out of primitives (cancel() never sets this)
            return None

        if (self.guard and not self._leveling and self.macro in GUARDED
                and pov is not None):
            found = hazard(pov)

            if found is not None:
                self.aborted = found
                self._leveling = True

                if self.steps == 0:
                    # Nothing ran yet: turn away instead.
                    self.macro = HAZARD_FALLBACK
                    self._queue = list(expand(HAZARD_FALLBACK, pitch))
                else:
                    self._queue, _ = _pitch_to(_snap(pitch), 0)

                if not self._queue:
                    self.finished = True
                    return None

        self.steps += 1
        return self._queue.pop(0)

    def cancel(self):
        self._queue = []


# ------------------------------------------------------------------ brightening

# Underground frames without torches are nearly black (median pixel ~12 of 255), so
# stone, coal and iron ore look alike. The policy's POV goes through a fixed levels +
# gamma curve: values up to BRIGHTEN_LO -> 0, BRIGHTEN_HI and above -> 255, gamma in
# between. Chosen on dark demo and probe frames; it is the same for every frame (no
# per-frame statistics), so training and evaluation see identical inputs. The hazard
# guard always uses the raw frame.
BRIGHTEN_LO = 4
BRIGHTEN_HI = 96
BRIGHTEN_GAMMA = 0.6

_levels = np.clip((np.arange(256) - BRIGHTEN_LO) / float(BRIGHTEN_HI - BRIGHTEN_LO), 0.0, 1.0)
BRIGHTEN_TABLE = np.round(255.0 * _levels ** BRIGHTEN_GAMMA).astype(np.uint8)


def brighten(pov):
    """
    The brightened copy of an HxWx3 uint8 frame.
    """

    return BRIGHTEN_TABLE[np.asarray(pov, dtype=np.uint8)]


# ------------------------------------------------------------------ observation

# Inventory items shown to the policy (log1p counts), and items shown as 0/1.
OBS_ITEMS = ("cobblestone", "stone", "dirt", "coal", "iron_ore")
OBS_FLAGS = ("stone_pickaxe",)

POV_SHAPE = (64, 64, 3)
POV_SIZE = int(np.prod(POV_SHAPE))
NO_MACRO = N_MACROS                      # index of "no previous macro" in the one-hot
PREV_SIZE = N_MACROS + 1
INV_SIZE = len(OBS_ITEMS) + len(OBS_FLAGS)
FLAT_SIZE = POV_SIZE + 1 + PREV_SIZE + INV_SIZE      # without the depth features
DEPTH_SIZE = 2


def flat_size(depth_feature=False):
    """
    Length of the flat observation, with or without the two depth features.
    """

    return FLAT_SIZE + (DEPTH_SIZE if depth_feature else 0)


class DepthTracker:
    """
    Depth proxy for the policy (--depth-feature on), from what the macro executor
    knows; no game data (no position, no inventory):

        descent   completed stair_down macros minus completed stair_up macros
                  (dead reckoning: each one is meant to move one block down / up),
                  shown as descent / DESCENT_SCALE, clipped to +/-2
        steps     primitive steps taken in find_iron this episode,
                  shown as steps / STEPS_SCALE (the 8000-step budget of one visit),
                  clipped to 2

    Training (iron_env) and evaluation (agents.MacroAgent) drive it identically:
    reset() at the start of each episode, on_primitive() for every primitive sent to
    the environment, on_macro_end(executor) when a macro ends (only a completed
    stair macro counts; one cut short by a hazard, the stage ending or the episode
    ending does not).
    """

    DESCENT_SCALE = 40.0
    STEPS_SCALE = 8000.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.descent = 0
        self.steps = 0

    def on_primitive(self):
        self.steps += 1

    def on_macro_end(self, executor):
        if executor.completed:
            if executor.macro == STAIR_DOWN:
                self.descent += 1
            elif executor.macro == STAIR_UP:
                self.descent -= 1

    def features(self):
        return np.array([
            np.clip(self.descent / self.DESCENT_SCALE, -2.0, 2.0),
            min(self.steps / self.STEPS_SCALE, 2.0),
        ], dtype=np.float32)


def build_observation(pov, pitch, prev_macro, inventory, brighten_pov=True, depth=None):
    """
    The policy's observation as a dict:

        pov          64x64x3 uint8 (brightened unless brighten_pov is False)
        pitch        [pitch / 90]           (-1 = straight up, 1 = straight down)
        prev_macro   one-hot of length N_MACROS + 1 (last = none yet)
        inv          log1p counts of OBS_ITEMS, then 0/1 for OBS_FLAGS
        depth        DepthTracker.features(), only when depth is given
    """

    prev = np.zeros(PREV_SIZE, dtype=np.float32)
    prev[NO_MACRO if prev_macro is None else prev_macro] = 1.0

    counts = [np.log1p(max(0, inventory.get(item, 0))) for item in OBS_ITEMS]
    flags = [1.0 if inventory.get(item, 0) > 0 else 0.0 for item in OBS_FLAGS]

    pov = brighten(pov) if brighten_pov else np.asarray(pov, dtype=np.uint8)

    obs = {
        "pov": pov,
        "pitch": np.array([float(pitch) / 90.0], dtype=np.float32),
        "prev_macro": prev,
        "inv": np.array(counts + flags, dtype=np.float32),
    }

    if depth is not None:
        obs["depth"] = np.asarray(depth, dtype=np.float32).reshape(DEPTH_SIZE)

    return obs


def flatten_observation(obs):
    """
    The dict observation as one float32 vector (SB3 1.0 has no Dict support):
    POV pixels (0-255, HWC order), pitch, prev_macro, inv, then depth if present.
    """

    parts = [
        obs["pov"].reshape(-1).astype(np.float32),
        obs["pitch"],
        obs["prev_macro"],
        obs["inv"],
    ]

    if "depth" in obs:
        parts.append(obs["depth"])

    return np.concatenate(parts).astype(np.float32)


def split_flat(flat):
    """
    Inverse of flatten_observation for a batch (N, flat size) of numpy arrays or
    torch tensors: (pov N x 64 x 64 x 3, extras N x (flat size - POV_SIZE)), where the
    extras end with the depth features when they are on.
    """

    pov = flat[:, :POV_SIZE].reshape(-1, *POV_SHAPE)
    extras = flat[:, POV_SIZE:]
    return pov, extras
