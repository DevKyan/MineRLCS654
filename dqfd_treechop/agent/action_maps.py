import numpy as np


def _action(*buttons, attack=0, camera=(0, 0)):
    pressed = set(buttons)

    return {
        "attack": attack,
        "back": int("back" in pressed),
        "camera": np.array(camera, dtype=np.float32),
        "forward": int("forward" in pressed),
        "jump": int("jump" in pressed),
        "left": int("left" in pressed),
        "right": int("right" in pressed),
        "sneak": 0,
        "sprint": 0,
    }

_MOVEMENTS = (
    (),
    ("forward",),
    ("back",),
    ("left",),
    ("right",),
    ("forward", "left"),
    ("forward", "right"),
    ("back", "left"),
    ("back", "right"),
)

_TURN_DEGREES = 5
_CAMERA_DIRECTIONS = (
    (-1, 0),   # up
    (1, 0),    # down
    (0, -1),   # left
    (0, 1),    # right
    (-1, -1),  # up-left
    (-1, 1),   # up-right
    (1, -1),   # down-left
    (1, 1),    # down-right
)

_BUTTONS = (
    "attack", "back", "forward", "jump",
    "left", "right", "sneak", "sprint",
)


def _camera_bin(degrees):
    if abs(degrees) < _TURN_DEGREES / 2:
        return 0
    return _TURN_DEGREES if degrees > 0 else -_TURN_DEGREES


def action_key(action):
    pitch, yaw = action["camera"]
    buttons = tuple(int(action[name]) for name in _BUTTONS)
    return (*buttons, _camera_bin(pitch), _camera_bin(yaw))



TREECHOP_38_V1 = (
    # IDs 0–17: movement, with attack off/on for each movement.
    *(
        _action(*movement, attack=attack)
        for movement in _MOVEMENTS
        for attack in (0, 1)
    ),
    # IDs 18–33: stationary camera turns, with attack off/on.
    *(
        _action(
            attack=attack,
            camera=(pitch * _TURN_DEGREES, yaw * _TURN_DEGREES),
        )
        for pitch, yaw in _CAMERA_DIRECTIONS
        for attack in (0, 1)
    ),
    # IDs 34–37: stationary jump and forward jump, each with attack off/on.
    _action("jump"),
    _action("jump", attack=1),
    _action("jump", "forward"),
    _action("jump", "forward", attack=1),
)
#each item is a dictionary of all the unique action comobinations for an action that is taking
# place in game

_TREECHOP_38_IDS = {action_key(env_action): action_id for action_id, env_action in enumerate(TREECHOP_38_V1)}


def treechop_38_id(action):
    """Exact match only: expert actions outside the 38 combinations return None."""
    return _TREECHOP_38_IDS.get(action_key(action))


#----------------------------------TREECHOP_13_V2----------------------------------------------
# Reduced map built from the expert data: the 38-action map spent 14 IDs on back / strafe
# moves the experts used < 0.2% of the time each. Expert actions are mapped to the NEAREST
# of these 13 instead of requiring an exact match (99.1% of expert steps kept vs 88.4%).
TREECHOP_13_V2 = (
    _action(),                                            # 0  noop
    _action(attack=1),                                    # 1  attack
    _action("forward"),                                   # 2  forward
    _action("forward", attack=1),                         # 3  forward + attack
    _action("forward", "jump"),                           # 4  jump + forward
    _action(camera=(-_TURN_DEGREES, 0)),                  # 5  camera up
    _action(camera=(-_TURN_DEGREES, 0), attack=1),        # 6  camera up + attack
    _action(camera=(_TURN_DEGREES, 0)),                   # 7  camera down
    _action(camera=(_TURN_DEGREES, 0), attack=1),         # 8  camera down + attack
    _action(camera=(0, -_TURN_DEGREES)),                  # 9  camera left
    _action(camera=(0, -_TURN_DEGREES), attack=1),        # 10 camera left + attack
    _action(camera=(0, _TURN_DEGREES)),                   # 11 camera right
    _action(camera=(0, _TURN_DEGREES), attack=1),         # 12 camera right + attack
)


def treechop_13_id(action):
    """
    Nearest TREECHOP_13_V2 action ID for a recorded MineRL action, or None.
      - sprint and sneak are ignored
      - a camera turn beats movement; a diagonal turn counts as left / right
      - any jump counts as jump + forward
      - back / strafe moves without forward, camera or jump are dropped (None)
    """
    attack = int(action["attack"])
    pitch, yaw = (_camera_bin(float(v)) for v in action["camera"])

    if yaw:
        return (9 if yaw < 0 else 11) + attack
    if pitch:
        return (5 if pitch < 0 else 7) + attack
    if int(action["jump"]):
        return 4
    if int(action["forward"]):
        return 2 + attack
    if int(action["back"]) or int(action["left"]) or int(action["right"]):
        return None
    return attack   # 0 noop, 1 attack


# name -> (discrete actions, recorded action -> action ID or None)
ACTION_MAPS = {
    "TREECHOP_38_V1": (TREECHOP_38_V1, treechop_38_id),
    "TREECHOP_13_V2": (TREECHOP_13_V2, treechop_13_id),
}


if __name__ == "__main__":  # only print when run directly, not on import
    for i in TREECHOP_13_V2:
        print(i)