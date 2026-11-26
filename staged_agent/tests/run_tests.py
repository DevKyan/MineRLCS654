"""
Logic tests for the staged agent and the BC data code, runnable without MineRL,
Java, torch or gym:  python tests/run_tests.py

They check control flow on a mock environment (tests/mock_minerl.py), not
real Minecraft timing.
"""

import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE / "fake_gym"), str(ROOT), str(HERE), str(ROOT / "bc-training" / "baselines_2021")]

import stages                                            # noqa: E402
from mock_minerl import MockMineRL                       # noqa: E402
from evaluation import evaluate, run_episode, wrap_env   # noqa: E402

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append(condition)
    print("{} {}{}".format("PASS" if condition else "FAIL", name, " | " + detail if detail else ""))


class AlwaysAttack:
    """Stand-in policy: action 0 (attack) every step."""
    def reset(self):
        pass

    def get_action(self, pov):
        return 0


CONFIG = {"MAX_EPISODE_LEN": 18000, "CHOP_LOGS": 5, "HANDOFF_CONFIRM_STEPS": 5,
          "MAX_CONTROLLER_FAILS": 2,
          "STAGE_BUDGET": {"chop": 4000, "find_iron": 8000, "find_diamond": 12000}}


def episode(env, policies, seed=0, **overrides):
    config = dict(CONFIG, **overrides)
    policy_env, raw, stats = wrap_env(env, config["MAX_EPISODE_LEN"])
    return run_episode(seed, policies, policy_env, raw, stats, config, log=lambda *a: None)


def all_policies():
    return {s: AlwaysAttack() for s in stages.LEARNED}


# ------------------------------------------------------------------ stage function

def test_stage_function():
    cases = [
        ({}, stages.CHOP),
        ({"log": 4}, stages.CHOP),
        ({"log": 5}, stages.CRAFT_WOOD),
        ({"log": 2, "planks": 8, "crafting_table": 1}, stages.CRAFT_WOOD),   # 8+8+4 = 20 planks
        ({"log": 2, "planks": 4}, stages.CHOP),                                # table placed: 12 < 20
        ({"wooden_pickaxe": 1, "cobblestone": 3}, stages.GET_STONE),
        ({"wooden_pickaxe": 1, "cobblestone": 11}, stages.CRAFT_STONE),
        ({"stone_pickaxe": 1, "cobblestone": 0}, stages.FIND_IRON),
        ({"stone_pickaxe": 1, "iron_ore": 2, "iron_ingot": 1}, stages.CRAFT_IRON),
        ({"iron_pickaxe": 1}, stages.FIND_DIAMOND),
    ]
    wrong = [(inv, want, stages.current_stage(inv, 5)) for inv, want in cases
             if stages.current_stage(inv, 5) != want]
    check("stage function: {} inventories".format(len(cases)), not wrong, str(wrong) if wrong else "")


# ------------------------------------------------------------------ staged loop

def test_full_run():
    env = MockMineRL()
    r = episode(env, all_policies(), seed=7)
    check("full run reaches diamond", r["end_reason"] == "diamond", r["end_reason"])
    check("full run reward is 1571 (all 12 milestones)", r["reward"] == 1571, str(r["reward"]))
    order = sorted(r["stage_entered_at"], key=r["stage_entered_at"].get)
    check("stages entered in order", order == stages.ORDER, str(order))
    gaps = np.diff(r["log_gain_steps"]).tolist()
    check("log gains every 60 steps (mock chop time)", gaps == [60] * (len(r["log_gain_steps"]) - 1),
          "log steps {}".format(r["log_gain_steps"]))
    check("seed reaches the environment", env.seeded_with == 7, str(env.seeded_with))
    check("no controller failures", r["controller_failures"] == {}, str(r["controller_failures"]))
    print("     steps per stage entry:", r["stage_entered_at"], "| total steps", r["steps"])


def test_no_iron_policy():
    policies = all_policies()
    policies[stages.FIND_IRON] = None
    r = episode(MockMineRL(), policies)
    check("no find_iron policy stops at find_iron with reward 99",
          r["end_reason"] == "no policy for find_iron" and r["reward"] == 99
          and r["furthest_stage"] == stages.FIND_IRON,
          "{} / {} / {}".format(r["end_reason"], r["reward"], r["furthest_stage"]))


def test_placement_fails():
    r = episode(MockMineRL(place_always_fails=True), all_policies())
    check("failed placement ends in craft_wood, names the step, reward 11",
          r["end_reason"] == "controller failed in craft_wood: place crafting_table (under the feet and in front)"
          and r["reward"] == 11,
          "{} / {}".format(r["end_reason"], r["reward"]))


def test_tables_lost():
    r5 = episode(MockMineRL(table_drops_itself=False), all_policies(), CHOP_LOGS=5)
    check("tables lost, 5 logs: stops in craft_iron for lack of fuel wood",
          r5["end_reason"] == "controller failed in craft_iron: need 1 planks, no logs left",
          "{} / reward {}".format(r5["end_reason"], r5["reward"]))
    r6 = episode(MockMineRL(table_drops_itself=False), all_policies(), CHOP_LOGS=6)
    check("tables lost, 6 logs: reaches diamond", r6["end_reason"] == "diamond",
          "{} / reward {}".format(r6["end_reason"], r6["reward"]))


# ------------------------------------------------------------------ BC data

def fake_demo(n, items, rewards=None):
    """rendered.npz-like dict: items maps name -> (first index held, count from then on)."""
    rendered = {"reward": np.zeros(n)}
    for name, steps in items.items():
        arr = np.zeros(n, dtype=np.int64)
        for start, count in steps:
            arr[start:] = count
        rendered["observation$inventory$" + name] = arr
    for i, value in (rewards or {}).items():
        rendered["reward"][i] = value
    return rendered


def test_segments():
    from segments import segment_bounds
    full = fake_demo(200, {
        "crafting_table": [(40, 1)], "wooden_pickaxe": [(50, 1)], "stone_pickaxe": [(80, 1)],
        "iron_ore": [(100, 1), (120, 2), (140, 3)], "iron_ingot": [], "iron_pickaxe": [(160, 1)],
    }, rewards={190: 1024})
    partial = fake_demo(200, {"crafting_table": [(30, 1)], "stone_pickaxe": [(80, 1)],
                              "iron_ore": [(100, 1), (120, 2)]})
    cases = [
        ("treechop: every frame", segment_bounds({"reward": np.zeros(100)}, "chop"), (0, 100)),
        ("chop ends at first table", segment_bounds(full, "chop"), (0, 40)),
        ("find_iron: stone pickaxe -> 3 iron", segment_bounds(full, "find_iron"), (80, 140)),
        ("find_iron: only 2 ore -> last gain", segment_bounds(partial, "find_iron"), (80, 120)),
        ("find_diamond: iron pickaxe -> diamond action", segment_bounds(full, "find_diamond"), (160, 191)),
        ("find_diamond: no diamond -> none", segment_bounds(partial, "find_diamond"), None),
        ("find_iron: treechop -> none", segment_bounds({"reward": np.zeros(50)}, "find_iron"), None),
    ]
    for name, got, want in cases:
        check("segment " + name, got == want, "got {}, want {}".format(got, want))


def test_split():
    cache = Path(tempfile.mkdtemp())
    os.environ["BC_CACHE"] = str(cache)
    # bc_data imports common (torch + gym); give it a stand-in with only what bc_data uses
    sys.modules["common"] = types.SimpleNamespace(DATA_DIR=cache, dataset_action_batch_to_actions=None)
    sys.modules["tqdm"] = types.SimpleNamespace(tqdm=lambda x, **k: x)
    import bc_data

    d = cache / "chop" / "treechop"
    d.mkdir(parents=True)
    demos, per_demo = 10, 20
    n = demos * per_demo
    np.save(d / "pov.npy", np.zeros((n, 64, 64, 3), dtype=np.uint8))
    action = np.arange(n) % 7
    action[::5] = -1                                     # some frames have no action
    np.save(d / "action.npy", action)
    ends = np.zeros(n, dtype=bool)
    ends[per_demo - 1::per_demo] = True
    np.save(d / "segment_end.npy", ends)
    (d / "info.json").write_text(json.dumps({"frames": n, "labels": bc_data.LABELS}))

    frames = bc_data.DemoFrames(["treechop"], "chop")
    train, val = frames.split(0.1, seed=0)
    train_ids = {(s, a) for s, a, _, _ in train.demos}
    val_ids = {(s, a) for s, a, _, _ in val.demos}
    check("split holds out 1 of 10 demos", len(val.demos) == 1 and len(train.demos) == 9,
          "{} / {}".format(len(train.demos), len(val.demos)))
    check("split: no demo in both, none lost", not (train_ids & val_ids) and len(train_ids | val_ids) == 10)
    check("split: frame counts add up (160 labelled)", len(train) + len(val) == len(frames) == 160,
          "{} + {} vs {}".format(len(train), len(val), len(frames)))
    check("labels() matches the labelled frames", len(train.labels()) == len(train)
          and set(np.unique(train.labels())) <= set(range(7)))
    povs, acts = val.load_chunk(list(range(len(val.demos))))
    check("validation chunk loads its demo's frames", len(povs) == len(acts) == len(val))


def test_csv_and_compare():
    import contextlib
    import io
    import subprocess
    import compare_results

    csv_path = Path(tempfile.mkdtemp()) / "mock.csv"
    config = dict(CONFIG)
    evaluate([0, 1, 2], all_policies(), wrap_env(MockMineRL(), config["MAX_EPISODE_LEN"]),
             config, csv_path, log=lambda *a: None)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        compare_results.main([str(csv_path)])
    lines = {line.split("  ")[0].strip(): line.split()[-1] for line in printed.getvalue().splitlines()
             if line.strip() and not line.startswith(" ")}
    check("CSV -> compare: 3 episodes, all reach diamond, logs every 60 steps",
          lines.get("episodes") == "3" and lines.get("diamond") == "100%"
          and lines.get("steps between logs (median)") == "60",
          str({k: lines.get(k) for k in ("episodes", "diamond", "steps between logs (median)")}))
    for script in (["run_agent.py", "--help"], ["run_agent.py", "test", "--help"], ["compare_results.py"]):
        result = subprocess.run([sys.executable] + script, cwd=str(ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, universal_newlines=True)
        check("command line: " + " ".join(script), "usage" in result.stdout.lower() or "Compare" in result.stdout,
              result.stdout.splitlines()[0] if result.stdout else "no output")


def test_video():
    try:
        import cv2
    except ImportError:
        print("SKIP video recorder (OpenCV not installed)")
        return
    video_dir = Path(tempfile.mkdtemp()) / "videos"
    config = dict(CONFIG)
    policy_env, raw, stats = wrap_env(MockMineRL(), config["MAX_EPISODE_LEN"], str(video_dir), config["CHOP_LOGS"])
    r = run_episode(7, all_policies(), policy_env, raw, stats, config, log=lambda *a: None)
    policy_env.close()
    path = video_dir / "seed7.mp4"
    check("video: saved as seed7.mp4", path.exists(), str(sorted(p.name for p in video_dir.glob("*"))))
    capture = cv2.VideoCapture(str(path))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    check("video: one frame per step plus the first", frames == r["steps"] + 1,
          "{} frames for {} steps".format(frames, r["steps"]))
    check("video: frames enlarged to 256x256", size == (256, 256), str(size))


def test_attack_by_stage():
    from env_components import ActionShaping
    from mock_minerl import MockActionSpace

    class Raw:                                   # just MineRL's noop() action space
        action_space, observation_space = MockActionSpace(), None

    shaping = ActionShaping(Raw(), always_attack=True)
    with_attack = shaping.action(1)["attack"]
    shaping.always_attack = False
    without_attack = shaping.action(1)["attack"]
    check("ActionShaping: forward attacks only when always_attack is on; action 0 always attacks",
          with_attack == 1 and without_attack == 0 and shaping.action(0)["attack"] == 1,
          "on {} / off {} / action0 {}".format(with_attack, without_attack, shaping.action(0)["attack"]))

    seen = {}
    config = dict(CONFIG)
    policy_env, raw, stats = wrap_env(MockMineRL(), config["MAX_EPISODE_LEN"])

    class Spy(AlwaysAttack):                     # records the setting each policy acts under
        def __init__(self, stage):
            self.stage = stage

        def get_action(self, pov):
            seen.setdefault(self.stage, set()).add(policy_env.always_attack)
            return 0

    r = run_episode(0, {s: Spy(s) for s in stages.LEARNED}, policy_env, raw, stats, config, log=lambda *a: None)
    check("attack held while chopping, not in find_iron / find_diamond",
          seen == {"chop": {True}, "find_iron": {False}, "find_diamond": {False}} and r["end_reason"] == "diamond",
          "{} / {}".format(seen, r["end_reason"]))


def load_label_function():
    """dataset_action_batch_to_actions from common.py, without importing torch."""
    import ast
    import math
    source = (ROOT / "bc-training" / "baselines_2021" / "common.py").read_text()
    fn = [n for n in ast.parse(source).body
          if isinstance(n, ast.FunctionDef) and n.name == "dataset_action_batch_to_actions"][0]
    namespace = {"np": np, "math": math}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "common.py", "exec"), namespace)
    return namespace["dataset_action_batch_to_actions"]


def original_labels(acts, camera_margin=5):
    """The per-frame rule before summed turns, copied from the original common.py."""
    camera_actions, attack_actions = acts["camera"], acts["attack"]
    forward_actions, jump_actions = acts["forward"], acts["jump"]
    actions = np.zeros((len(camera_actions),), dtype=np.int64)
    for i in range(len(camera_actions)):
        if camera_actions[i][0] < -camera_margin:
            actions[i] = 3
        elif camera_actions[i][0] > camera_margin:
            actions[i] = 4
        elif camera_actions[i][1] > camera_margin:
            actions[i] = 5
        elif camera_actions[i][1] < -camera_margin:
            actions[i] = 6
        elif forward_actions[i] == 1:
            actions[i] = 2 if jump_actions[i] == 1 else 1
        elif attack_actions[i] == 1:
            actions[i] = 0
        else:
            actions[i] = -1
    return actions


def demo_actions(camera, forward=0, attack=0):
    n = len(camera)
    return {"camera": np.array(camera, dtype=float).reshape(n, 2), "forward": np.full(n, forward),
            "jump": np.zeros(n, dtype=int), "attack": np.full(n, attack)}


def test_turn_labels():
    label = load_label_function()
    pan = demo_actions([[0, 2]] * 20, forward=1)
    got = label(pan)
    want = np.ones(20, dtype=int)
    want[[4, 9, 14, 19]] = 5
    check("labels: slow 40-degree pan -> 4 right turns where the sum reaches 10", np.array_equal(got, want),
          "turns at {}; old rule gives {} turns".format(np.flatnonzero(got == 5).tolist(),
                                                       int((original_labels(pan) == 5).sum())))
    got = label(demo_actions([[0, 35]] + [[0, 0]] * 5, attack=1))
    check("labels: 35-degree flick -> 3 turns on consecutive frames", got.tolist() == [5, 5, 5, 0, 0, 0],
          str(got.tolist()))
    got = label(demo_actions([[0, 3], [0, -3]] * 10, attack=1))
    check("labels: back-and-forth jitter -> no turns", not np.isin(got, [3, 4, 5, 6]).any(), str(got.tolist()))
    got = label(demo_actions([[-12, 11], [0, 0]], attack=1))
    check("labels: both axes past 10 -> larger (up) first, then right", got.tolist() == [3, 5], str(got.tolist()))
    rng = np.random.default_rng(0)
    rand = {"camera": rng.normal(0, 6, (500, 2)), "forward": rng.integers(0, 2, 500),
            "jump": rng.integers(0, 2, 500), "attack": rng.integers(0, 2, 500)}
    check("labels: accumulate_turns=False reproduces the original rule exactly",
          np.array_equal(label(rand, accumulate_turns=False), original_labels(rand)))


def test_attack_unless_up():
    from env_components import ActionShaping
    from mock_minerl import MockActionSpace

    class Raw:
        action_space, observation_space = MockActionSpace(), None

    s = ActionShaping(Raw(), always_attack=True)
    s.up_limit = 45
    to_minus_40 = [s.action(3)["attack"] for _ in range(4)]          # -10 .. -40
    up_past = s.action(3)["attack"]                                  # -50
    forward_up = s.action(1)["attack"]                               # still -50
    chose_attack = s.action(0)["attack"]                             # policy picked attack
    back_down = [s.action(4)["attack"] for _ in range(2)]            # -40, -30
    for _ in range(20):
        s.action(4)
    got = (to_minus_40, up_past, forward_up, chose_attack, back_down, s.pitch)
    check("held attack stops only past 45 degrees up; action 0 still attacks; pitch capped at 90",
          got == ([1, 1, 1, 1], 0, 0, 1, [1, 1], 90.0), str(got))

    first = {}
    config = dict(CONFIG, ALWAYS_ATTACK_STAGES=list(stages.LEARNED),
                  ATTACK_UP_LIMIT={"find_iron": 45, "find_diamond": 45})
    policy_env, raw, stats = wrap_env(MockMineRL(), config["MAX_EPISODE_LEN"])

    class Spy(AlwaysAttack):                       # chop turns up 20 degrees first, then attacks
        def __init__(self, stage):
            self.stage, self.calls = stage, 0

        def get_action(self, pov):
            first.setdefault(self.stage, (policy_env.always_attack, policy_env.up_limit, policy_env.pitch))
            self.calls += 1
            return 3 if self.stage == stages.CHOP and self.calls <= 2 else 0

    r = run_episode(0, {st: Spy(st) for st in stages.LEARNED}, policy_env, raw, stats, config, log=lambda *a: None)
    want = {"chop": (True, None, 0.0), "find_iron": (True, 45, 0.0), "find_diamond": (True, 45, 0.0)}
    check("stage settings: chop no limit, underground 45; pitch reset at each stage; reaches diamond",
          first == want and r["end_reason"] == "diamond", "{} / {}".format(first, r["end_reason"]))


def test_tunnel_placement():
    env, lines = MockMineRL(stone_pickaxe_uses=20), []

    class Tunneller(AlwaysAttack):               # find_iron walks into a tunnel first, then mines
        def __init__(self):
            self.calls = 0

        def get_action(self, pov):
            self.calls += 1
            return 1 if self.calls <= 3 else 0

    policies = all_policies()
    policies[stages.FIND_IRON] = Tunneller()
    config = dict(CONFIG)
    policy_env, raw, stats = wrap_env(env, config["MAX_EPISODE_LEN"])
    r = run_episode(0, policies, policy_env, raw, stats, config, log=lines.append)
    fallbacks = sum("trying in front" in line for line in lines)
    check("tunnel: worn-out pickaxe re-crafted with the table placed in front; still reaches diamond",
          r["end_reason"] == "diamond" and r["reward"] == 1571 and r["controller_failures"] == {}
          and env.pickaxes_broken >= 1 and fallbacks >= 2,
          "{} / reward {} / failures {} / pickaxes broken {} / in-front placements {}".format(
              r["end_reason"], r["reward"], r["controller_failures"], env.pickaxes_broken, fallbacks))


def test_end_labels():
    from evaluation import describe_env_end

    def label(steps, diamond=False, reason="env_done"):
        stats = types.SimpleNamespace(steps=steps, got_diamond=diamond)
        return describe_env_end(reason, stats, {"MAX_EPISODE_LEN": 18000})

    got = [label(5000, diamond=True), label(17977), label(18000), label(17793), label(4045),
           label(3000, reason="budget used up in chop")]
    want = ["diamond", "time limit", "time limit", "died", "died", "budget used up in chop"]
    check("end labels: diamond / MineRL clock = time limit / earlier = died / others unchanged",
          got == want, str(got))


def test_temperature():
    import subprocess
    import agents
    seen = []
    sys.modules["bc_agent"] = types.SimpleNamespace(
        BCAgent=lambda path, space, device, temperature: seen.append((path, temperature)) or "bc agent")
    env = types.SimpleNamespace(action_space="7 actions")
    config = {"POLICIES": {"chop": "bc:models/chop_all.pth", "find_iron": None},
              "DEVICE": "cpu", "BC_TEMPERATURE": 0.5}
    policies = agents.create_policies(env, config)
    del sys.modules["bc_agent"]
    help_text = subprocess.run([sys.executable, "run_agent.py", "test", "--help"], cwd=str(ROOT),
                               stdout=subprocess.PIPE, universal_newlines=True).stdout
    check("temperature reaches the BC agent; --temperature is an option",
          seen == [("models/chop_all.pth", 0.5)] and policies["find_iron"] is None
          and "--temperature" in help_text, "{} / option listed: {}".format(seen, "--temperature" in help_text))


def test_gain_steps():
    from segments import steps_to_next_gain
    logs = {"reward": np.zeros(7), "observation$inventory$log": np.array([0, 0, 1, 1, 1, 2, 2])}
    cases = [
        ("log counts", steps_to_next_gain(logs, "chop", 0, 7), [1, 0, 2, 1, 0, -1, -1]),
        ("segment starting mid-demo", steps_to_next_gain(logs, "chop", 2, 4), [2, 1, 0, -1]),
        ("treechop rewards", steps_to_next_gain({"reward": np.array([0, 0, 1, 0, 1])}, "chop", 0, 5),
         [2, 1, 0, 1, 0]),
        ("iron ore", steps_to_next_gain({"reward": np.zeros(4), "observation$inventory$iron_ore": np.array([0, 1, 1, 2])},
                                        "find_iron", 0, 4), [0, 1, 0, -1]),
        ("diamond reward", steps_to_next_gain({"reward": np.array([0, 0, 0, 1024, 0])}, "find_diamond", 0, 5),
         [3, 2, 1, 0, -1]),
    ]
    wrong = [(name, got.tolist(), want) for name, got, want in cases if got.tolist() != want]
    check("steps to next gain: logs, mid-demo start, treechop, iron, diamond", not wrong, str(wrong))


def test_load_chunk_gain():
    import bc_data
    cache = Path(tempfile.mkdtemp())
    d = cache / "chop" / "treechop"
    d.mkdir(parents=True)
    n = 40
    np.save(d / "pov.npy", np.zeros((n, 64, 64, 3), dtype=np.uint8))
    action = np.arange(n) % 7
    action[::5] = -1
    np.save(d / "action.npy", action)
    ends = np.zeros(n, dtype=bool)
    ends[[19, 39]] = True
    np.save(d / "segment_end.npy", ends)
    np.save(d / "steps_to_gain.npy", np.arange(n))
    (d / "info.json").write_text(json.dumps({"frames": n, "labels": bc_data.LABELS}))
    bc_data.CACHE_DIR = cache
    frames = bc_data.DemoFrames(["treechop"], "chop")
    povs, actions, gains = frames.load_chunk([0, 1], with_gain=True)
    plain = frames.load_chunk([0, 1])
    want = np.flatnonzero(action != -1)          # steps_to_gain was 0, 1, 2, ...: equals the frame index
    check("load_chunk(with_gain=True) returns each labelled frame's steps to gain",
          gains.tolist() == want.tolist() and actions.tolist() == action[want].tolist() and len(plain) == 2,
          "first gains {}".format(gains[:6].tolist()))


def test_dig_recovery():
    config = dict(CONFIG, CHOP_LOGS=6)

    lines = []
    policy_env, raw, stats = wrap_env(MockMineRL(stuck_digging=1), config["MAX_EPISODE_LEN"])
    r = run_episode(0, all_policies(), policy_env, raw, stats, config, log=lines.append)
    stalls = sum("moving to a new spot" in line for line in lines)
    shuffles = [d[2] for d in r["drop_in"]]
    check("dig recovery: a stuck spot is left behind (after one shuffle that does not drop in), "
          "digging resumes elsewhere, run reaches diamond",
          r["end_reason"] == "diamond" and r["controller_failures"] == {} and stalls == 1
          and shuffles == ["not in"],
          "{} / failures {} / moves {} / shuffles {}".format(r["end_reason"], r["controller_failures"],
                                                           stalls, shuffles))

    lines = []
    policy_env, raw, stats = wrap_env(MockMineRL(stuck_digging=100), config["MAX_EPISODE_LEN"])
    r = run_episode(0, all_policies(), policy_env, raw, stats, config, log=lines.append)
    check("dig recovery: every spot stuck -> gives up after 3 attempts with the usual message",
          r["end_reason"] == "controller failed in get_stone: dig for cobblestone (0 of 11)"
          and any("attempt 3 of 3" in line for line in lines) and r["reward"] == 19,
          "{} / reward {}".format(r["end_reason"], r["reward"]))


def test_stack_indices():
    from segments import stack_indices
    got = stack_indices([0, 5, 13], [0, 0, 10], 4).tolist()
    want = [[0, 0, 0, 0], [5, 1, 0, 0], [13, 10, 10, 10]]
    check("frame stack indices: newest first, every 4 steps, never before the demo start", got == want, str(got))


def test_stack_consistency():
    from segments import STACK_SPACING as train_spacing, gather_stack
    from env_components import STACK_SPACING as play_spacing, stacked_frames
    block = np.stack([np.full((2, 2, 3), i, dtype=np.uint8) for i in range(21)])
    keep = (4 - 1) * play_spacing + 1                    # what BCAgent keeps
    bad = []
    for p in (0, 3, 7, 12, 13, 20):
        trained = gather_stack(block, [p], [0], 4)[0]
        history = list(block[:p + 1])[-keep:]
        played = stacked_frames(history, 4)
        if not np.array_equal(trained, played):
            bad.append((p, trained[0, 0, ::3].tolist(), played[0, 0, ::3].tolist()))
    check("frame stacks: training and play build the same stack (spacing {} = {})".format(train_spacing, play_spacing),
          not bad and train_spacing == play_spacing, str(bad))


def test_load_chunk_frames():
    import bc_data
    cache = Path(tempfile.mkdtemp())
    d = cache / "chop" / "treechop"
    d.mkdir(parents=True)
    n = 40
    pov = np.zeros((n, 64, 64, 3), dtype=np.uint8)
    pov[:, 0, 0, 0] = np.arange(n)                       # each frame carries its own index
    np.save(d / "pov.npy", pov)
    action = np.arange(n) % 7
    action[::5] = -1
    np.save(d / "action.npy", action)
    ends = np.zeros(n, dtype=bool)
    ends[[19, 39]] = True
    np.save(d / "segment_end.npy", ends)
    np.save(d / "steps_to_gain.npy", np.arange(n))
    (d / "info.json").write_text(json.dumps({"frames": n, "labels": bc_data.LABELS}))
    bc_data.CACHE_DIR = cache
    frames = bc_data.DemoFrames(["treechop"], "chop")
    block, positions, starts, actions, gains = frames.load_chunk_frames([0, 1])
    labelled = np.flatnonzero(action != -1)
    ok = (len(block) == n and block[positions, 0, 0, 0].tolist() == labelled.tolist()
          and set(starts.tolist()) == {0, 20} and actions.tolist() == action[labelled].tolist()
          and gains.tolist() == labelled.tolist())
    check("load_chunk_frames: whole-demo block, labelled positions, demo starts", ok,
          "block {} / starts {}".format(len(block), sorted(set(starts.tolist()))))


def test_stage_tally():
    import compare_results

    # Gains survive a death: the inventory empties, the totals stay.
    class Dies:
        action_space = None
        observation_space = None
        def __init__(self):
            self.shown = [{"cobblestone": 2}, {"cobblestone": 5, "iron_ore": 1}, {}]
        def reset(self):
            return {"inventory": {}}
        def step(self, action):
            return {"inventory": self.shown.pop(0)}, 0.0, False, {}
    from evaluation import EpisodeStats
    stats = EpisodeStats(Dies())
    stats.reset()
    for _ in range(3):
        stats.step(None)
    died_ok = stats.gained == {"cobblestone": 5, "iron_ore": 1}

    # Full mock run: per-stage steps add up to the episode; logs come from chop,
    # iron ore from find_iron; compare_results reads the rates.
    csv_path = Path(tempfile.mkdtemp()) / "tally.csv"
    config = dict(CONFIG)
    evaluate([0], all_policies(), wrap_env(MockMineRL(), config["MAX_EPISODE_LEN"]),
             config, csv_path, log=lambda *a: None)
    row = compare_results.load(str(csv_path))[0]
    per_stage = row["stage_steps"]
    gains = row["stage_gained"]
    run_ok = (sum(per_stage.values()) == int(row["steps"])
              and set(per_stage) == set(stages.ORDER)
              and gains["chop"].get("log", 0) >= 5 and gains["find_iron"].get("iron_ore") == 3
              and json.loads(row["gained"])["iron_ore"] == 3)
    summary = compare_results.summarize([row])
    blocks = sum(gains["find_iron"].get(i, 0) for i in compare_results.MINED_ITEMS)
    rate_ok = summary["find_iron blocks / 1000 steps"] == "{:.1f}".format(1000 * blocks / per_stage["find_iron"])
    old_row = dict(row, stage_steps=None, stage_gained=None)     # CSVs from before these columns
    old_ok = compare_results.summarize([old_row])["find_iron blocks / 1000 steps"] == "-"
    check("stage tally: gains survive death; stage steps add up; find_iron rates in compare; old CSVs ok",
          died_ok and run_ok and rate_ok and old_ok,
          "died {} / steps {} vs {} / find_iron {} / rate {}".format(
              stats.gained, per_stage, row["steps"], gains.get("find_iron"),
              summary["find_iron blocks / 1000 steps"]))


def test_find_iron_start():
    from start_envs import FIND_IRON_START_ITEMS, START_CHOICES

    class StartWithItems(MockMineRL):
        """The mock, starting with the find_iron start's inventory (as the custom MineRL env does)."""
        def reset(self):
            super().reset()
            for item in FIND_IRON_START_ITEMS:
                self.inv[item["type"]] += item["quantity"]
            self._shown_inventory = dict(self.inv)
            return self._obs()

    start_inventory = {item["type"]: item["quantity"] for item in FIND_IRON_START_ITEMS}
    r = episode(StartWithItems(), all_policies(), CHOP_LOGS=6)
    order = sorted(r["stage_entered_at"], key=r["stage_entered_at"].get)
    check("find_iron start: inventory means get_stone; runs get_stone -> craft_stone -> find_iron "
          "-> diamond without chopping or controller failures",
          "find_iron" in START_CHOICES
          and stages.current_stage(start_inventory, 6) == stages.GET_STONE
          and order == stages.ORDER[2:] and r["stage_entered_at"]["get_stone"] == 0
          and r["end_reason"] == "diamond" and r["controller_failures"] == {}
          and r["log_gain_steps"] == [],
          "{} / {} / failures {}".format(order, r["end_reason"], r["controller_failures"]))


def test_water_measures():
    from env_components import WATER_BLUENESS, blueness, lower_blue_share

    def frame(rgb):
        return np.tile(np.array(rgb, dtype=np.uint8), (64, 64, 1))

    # Whole-frame mean colors of looking-down frames in the digvid40 videos.
    water = [(69, 75, 121), (68, 75, 120), (58, 69, 108)]                      # seed 176, swamp
    dry = [(56, 65, 30), (39, 43, 30), (62, 91, 43), (41, 49, 32), (73, 96, 47), (55, 72, 39)]
    wrong = [rgb for rgb in water if blueness(frame(rgb)) < WATER_BLUENESS]
    wrong += [rgb for rgb in dry if blueness(frame(rgb)) >= WATER_BLUENESS]
    check("water check: the 3 water and 6 dry looking-down colors from the videos are told apart",
          not wrong, "misread {}".format(wrong))

    half = frame((73, 96, 47))
    half[32:] = (61, 69, 129)
    shares = (lower_blue_share(half), lower_blue_share(half[::-1]), lower_blue_share(frame((73, 96, 47))))
    check("lower_blue_share: water in the lower half 1.0, only in the upper half 0.0, grass 0.0",
          shares == (1.0, 0.0, 0.0), str(shares))


def water_episode(water):
    lines = []
    env = MockMineRL(water=water)
    policy_env, raw, stats = wrap_env(env, CONFIG["MAX_EPISODE_LEN"])
    r = run_episode(0, all_policies(), policy_env, raw, stats, dict(CONFIG), log=lines.append)
    return r, lines


def test_water():
    r, _ = water_episode(None)
    checks, escapes = r["water"]["checks"], r["water"]["escapes"]
    check("water, dry ground: one check each in craft_wood, get_stone, at the top of dig_to_bedrock "
          "and at bedrock, all dry, no swimming",
          [c[1] for c in checks] == ["craft_wood", "get_stone", "dig_to_bedrock", "bedrock"]
          and not any(c[3] for c in checks)
          and escapes == [] and r["end_reason"] == "diamond", "{} / {}".format(checks, escapes))

    r, lines = water_episode("shore")
    checks, escapes = r["water"]["checks"], r["water"]["escapes"]
    entered = r["stage_entered_at"]
    first = checks[0] if checks else [None] * 4
    check("water, shore: seen in craft_wood before the table goes down, one swim to land, "
          "then dry; reaches diamond without controller failures",
          first[1] == "craft_wood" and first[3] and entered["craft_wood"] < first[0] < entered["get_stone"]
          and [e[2] for e in escapes] == ["land"] and not any(c[3] for c in checks[1:])
          and r["end_reason"] == "diamond" and r["controller_failures"] == {},
          "{} / {} / {}".format(checks, escapes, r["end_reason"]))

    r, lines = water_episode("lake")
    escapes = r["water"]["escapes"]
    check("water, lake (no land): gives up swimming each time (craft_wood + 6 digs = 7), "
          "then fails in get_stone as before",
          [e[2] for e in escapes] == ["gave up"] * 7
          and r["end_reason"] == "controller failed in get_stone: dig for cobblestone (0 of 11)",
          "{} escapes {} / {}".format(len(escapes), sorted(set(e[2] for e in escapes)), r["end_reason"]))

    import compare_results
    csv_path = Path(tempfile.mkdtemp()) / "lake.csv"
    config = dict(CONFIG)
    evaluate([0], all_policies(), wrap_env(MockMineRL(water="lake"), config["MAX_EPISODE_LEN"]),
             config, csv_path, log=lambda *a: None)
    rows = compare_results.load(str(csv_path))
    summary = compare_results.summarize(rows)
    old = compare_results.summarize([dict(rows[0], water=None)])        # CSVs from before the water check
    got = [summary[k] for k in ("get_stone failed / reached", "  ...of which gained nothing",
                                "episodes that met water", "water escapes: land / gave up")]
    check("compare: lake run shows 1/1 get_stone failed, gained nothing, met water, 0 land / 7 gave up; "
          "old CSVs show '-'",
          got == ["1/1", "1", "1/1", "0/7"] and old["episodes that met water"] == "-", str(got))


def mock_episode(**kwargs):
    lines = []
    env = MockMineRL(**kwargs)
    policy_env, raw, stats = wrap_env(env, CONFIG["MAX_EPISODE_LEN"])
    r = run_episode(0, all_policies(), policy_env, raw, stats, dict(CONFIG), log=lines.append)
    return r, env, lines


def test_table_after_chop():
    r, env, _ = mock_episode(ceiling=2)
    check("table after chop, low canopy: placed in front on the 1st direction (no jump), not stuck, "
          "taken back; reaches diamond without controller failures",
          [t[1:] for t in r["table_place"]] == [["front", 1, True]] and not env.wedged
          and r["end_reason"] == "diamond" and r["controller_failures"] == {},
          "{} / wedged {} / {} / {}".format(r["table_place"], env.wedged, r["end_reason"], r["controller_failures"]))

    r, env, lines = mock_episode(blocked_front=2)
    misses = sum("could not place crafting_table in front" in line for line in lines)
    check("table after chop, 2 directions blocked by logs: placed in front on the 3rd direction; reaches diamond",
          [t[1:] for t in r["table_place"]] == [["front", 3, True]] and misses == 2 and r["end_reason"] == "diamond",
          "{} / misses {} / {}".format(r["table_place"], misses, r["end_reason"]))

    r, env, _ = mock_episode(blocked_front=4)
    check("table after chop, all 4 directions blocked: under the feet as a last resort; reaches diamond",
          [t[1:] for t in r["table_place"]] == [["below", 4, None]] and r["end_reason"] == "diamond",
          "{} / {}".format(r["table_place"], r["end_reason"]))

    r, env, _ = mock_episode(blocked_front=4, ceiling=2)
    check("table after chop, all directions blocked and a low canopy: the last resort under the feet "
          "still gets stuck (the case this order avoids), and get_stone fails as before",
          [t[1] for t in r["table_place"]][:1] == ["below"] and env.wedged
          and r["end_reason"] == "controller failed in get_stone: dig for cobblestone (0 of 11)",
          "{} / wedged {} / {}".format(r["table_place"], env.wedged, r["end_reason"]))

    r, env, _ = mock_episode(place_always_fails=True)
    check("table after chop, nothing can be placed: 4 directions in front, then under the feet, "
          "then the usual failure",
          [t[1:] for t in r["table_place"]][:1] == [["failed", 4, None]]
          and r["end_reason"] == "controller failed in craft_wood: place crafting_table (under the feet and in front)",
          "{} / {}".format(r["table_place"][:1], r["end_reason"]))

    import compare_results
    csv_path = Path(tempfile.mkdtemp()) / "front.csv"
    config = dict(CONFIG)
    evaluate([0], all_policies(), wrap_env(MockMineRL(blocked_front=2), config["MAX_EPISODE_LEN"]),
             config, csv_path, log=lambda *a: None)
    rows = compare_results.load(str(csv_path))
    summary = compare_results.summarize(rows)
    old = compare_results.summarize([dict(rows[0], table_place=None)])     # CSVs from before this change
    got = [summary[k] for k in ("chop table: front/below/fail", "  ...front, 1st direction",
                                "  ...front, taken back")]
    check("compare: run with 2 blocked directions shows 1/0/0, 0 on the 1st direction, 1/1 taken back; "
          "old CSVs '-'", got == ["1/0/0", "0", "1/1"] and old["chop table: front/below/fail"] == "-",
          str(got))


def test_drop_in():
    from controllers import SHUFFLE
    check("drop_in spiral: 12 legs of 1-6 steps, 42 steps in all",
          len(SHUFFLE) == 12 and sum(n for _, n in SHUFFLE) == 42, str(SHUFFLE))

    lines = []
    policy_env, raw, stats = wrap_env(MockMineRL(edge=100), CONFIG["MAX_EPISODE_LEN"])
    r = run_episode(0, all_policies(), policy_env, raw, stats, dict(CONFIG), log=lines.append)
    moves = sum("moving to a new spot" in line for line in lines)
    shuffles = r["drop_in"]
    stone = r["stage_entered_at"]
    check("drop_in, standing on the edge at every spot: one shuffle drops in during get_stone, "
          "picks up the dirt lying at the bottom, digs on at that spot (no move); reaches diamond",
          [d[2] for d in shuffles] == ["in"] and moves == 0
          and stone["get_stone"] < shuffles[0][0] < stone["craft_stone"]
          and r["end_reason"] == "diamond" and r["controller_failures"] == {},
          "{} / moves {} / {} / {}".format(shuffles, moves, r["end_reason"], r["controller_failures"]))

    r_dry, _, _ = mock_episode()
    check("drop_in, normal digging: no stall, no shuffle", r_dry["drop_in"] == [], str(r_dry["drop_in"]))

    import compare_results
    csv_path = Path(tempfile.mkdtemp()) / "edge.csv"
    config = dict(CONFIG)
    evaluate([0], all_policies(), wrap_env(MockMineRL(edge=100), config["MAX_EPISODE_LEN"]),
             config, csv_path, log=lambda *a: None)
    rows = compare_results.load(str(csv_path))
    got = compare_results.summarize(rows)["drop-ins: in / tried"]
    old = compare_results.summarize([dict(rows[0], drop_in=None)])["drop-ins: in / tried"]
    check("compare: edge run shows 1/1 drop-ins; old CSVs '-'", got == "1/1" and old == "-",
          "{} / {}".format(got, old))


def test_dig_to_bedrock():
    r, env, lines = mock_episode()
    d = r["descent"]
    stage = r["stage_entered_at"]
    check("dig_to_bedrock: once, as find_diamond starts (after craft_iron), ends at bedrock (mock depth 40), "
          "no shuffle; the policy runs there and reaches diamond, reward still 1571",
          [x[2] for x in d] == ["bedrock"] and stage["craft_iron"] < stage["find_diamond"] <= d[0][0] < d[0][1]
          and env.depth == 40 and d[0][4] == 0 and r["drop_in"] == []
          and r["end_reason"] == "diamond" and r["reward"] == 1571
          and sum("reached bedrock" in line for line in lines) == 1,
          "{} / depth {} / {} / {}".format(d, env.depth, r["end_reason"], r["reward"]))

    # Starting on the edge of the hole: in a full mock run find_iron never moves
    # the agent, so set up the spot directly (new spot, iron pickaxe, depth 10).
    from controllers import ScriptController
    env, lines = MockMineRL(edge=1), []
    policy_env, raw, stats = wrap_env(env, CONFIG["MAX_EPISODE_LEN"])
    policy_env.reset()
    env.inv["iron_pickaxe"], env.equipped, env.depth = 1, "iron_pickaxe", 10
    controller = ScriptController(raw, raw, log=lines.append, clock=lambda: stats.steps)
    controller.wait(2)
    ok = controller.dig_to_bedrock()
    d = controller.descents
    check("dig_to_bedrock on the edge of its hole: shuffles in once, digs on to bedrock; "
          "the shuffle is not counted with get_stone's drop-ins",
          ok and [x[2] for x in d] == ["bedrock"] and d[0][4] == 1 and env.depth == 40
          and controller.drop_ins == [],
          "{} / drop_ins {} / depth {}".format(d, controller.drop_ins, env.depth))

    r, env, lines = mock_episode(bedrock_depth=None)
    d = r["descent"]
    check("dig_to_bedrock with no bedrock: stops at the step limit, find_diamond still runs",
          [x[2] for x in d] == ["step limit"] and r["end_reason"] == "diamond"
          and sum("still digging after" in line for line in lines) == 1,
          "{} / {}".format(d, r["end_reason"]))

    r, env, lines = mock_episode(bedrock_depth=20)
    check("dig_to_bedrock, shallow bedrock: fewer blocks than at depth 40",
          r["descent"][0][2] == "bedrock" and env.depth == 20, "{} / depth {}".format(r["descent"], env.depth))

    import compare_results
    csv_path = Path(tempfile.mkdtemp()) / "descent.csv"
    config = dict(CONFIG)
    evaluate([0], all_policies(), wrap_env(MockMineRL(), config["MAX_EPISODE_LEN"]),
             config, csv_path, log=lambda *a: None)
    rows = compare_results.load(str(csv_path))
    summary = compare_results.summarize(rows)
    old = compare_results.summarize([dict(rows[0], descent=None)])
    got = [summary["descent: bedrock/limit/ended"], summary["  ...blocks dug (median)"]]
    check("compare: one descent to bedrock with its blocks; old CSVs '-'",
          got[0] == "1/0/0" and int(got[1]) == rows[0]["descent"][0][3] > 0
          and old["descent: bedrock/limit/ended"] == "-", "{} / {}".format(got, rows[0]["descent"]))


def test_find_diamond_start():
    from start_envs import FIND_DIAMOND_START_ITEMS, START_CHOICES, START_ITEMS

    class StartWithIronPickaxe(MockMineRL):
        """The mock, starting with the find_diamond start's inventory (as the custom MineRL env does)."""
        def reset(self):
            super().reset()
            for item in FIND_DIAMOND_START_ITEMS:
                self.inv[item["type"]] += item["quantity"]
            self._shown_inventory = dict(self.inv)
            return self._obs()

    start_inventory = {item["type"]: item["quantity"] for item in FIND_DIAMOND_START_ITEMS}
    env, lines = StartWithIronPickaxe(), []
    policy_env, raw, stats = wrap_env(env, CONFIG["MAX_EPISODE_LEN"])
    r = run_episode(0, all_policies(), policy_env, raw, stats, dict(CONFIG), log=lines.append)
    d = r["descent"]
    check("find_diamond start: inventory means find_diamond; digs from the surface through 3 dirt "
          "and 37 stone to bedrock (40 items), then the policy reaches diamond; nothing else runs",
          "find_diamond" in START_CHOICES and START_ITEMS["find_diamond"] is FIND_DIAMOND_START_ITEMS
          and stages.current_stage(start_inventory, 6) == stages.FIND_DIAMOND
          and list(r["stage_entered_at"]) == ["find_diamond"]
          and [x[2:4] for x in d] == [["bedrock", 40]] and env.depth == 40
          and r["end_reason"] == "diamond" and r["controller_failures"] == {},
          "{} / {} / depth {} / {}".format(list(r["stage_entered_at"]), d, env.depth, r["end_reason"]))

    class WetStart(StartWithIronPickaxe):
        pass

    env = WetStart(water="shore")
    policy_env, raw, stats = wrap_env(env, CONFIG["MAX_EPISODE_LEN"])
    r = run_episode(0, all_policies(), policy_env, raw, stats, dict(CONFIG), log=lambda *a: None)
    d = r["descent"]
    check("find_diamond start in water: swims to dry ground first, then digs to bedrock; reaches diamond",
          [e[2] for e in r["water"]["escapes"]] == ["land"] and [x[2] for x in d] == ["bedrock"]
          and env.depth == 40 and r["end_reason"] == "diamond",
          "{} / {} / depth {} / {}".format(r["water"]["escapes"], d, env.depth, r["end_reason"]))


if __name__ == "__main__":
    for test in (test_stage_function, test_full_run, test_no_iron_policy, test_placement_fails,
                 test_tables_lost, test_segments, test_split, test_csv_and_compare, test_video,
                 test_attack_by_stage, test_turn_labels, test_attack_unless_up,
                 test_tunnel_placement, test_end_labels, test_temperature, test_gain_steps,
                 test_load_chunk_gain, test_dig_recovery, test_stack_indices, test_stack_consistency,
                 test_load_chunk_frames, test_find_iron_start, test_stage_tally,
                 test_water_measures, test_water, test_table_after_chop,
                 test_drop_in, test_dig_to_bedrock, test_find_diamond_start):
        test()
    print("\n{} of {} checks passed".format(sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)
