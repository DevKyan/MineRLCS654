"""
Staged evaluation: the inventory decides the stage, the stage decides who acts.

    while the episode runs:
        stage = current stage, read from the inventory
        learned stage  -> run that stage's policy until the stage changes
        scripted stage -> run the controller for that stage

Every episode is seeded and written as one CSV row, so runs on the same seeds
can be compared directly.
"""

import csv
import json
import os
import time

import gym
import numpy as np

import stages
from controllers import ScriptController
from env_components import (
    ActionShaping,
    PovOnlyObservation,
    inventory_snapshot,
)

DIAMOND_REWARD = 1024

# MineRL's server runs its own mission clock, which ends episodes a few steps
# before MAX_EPISODE_LEN (17,977-17,999 steps in our runs). Endings this close
# to the limit are counted as the time limit.
TIME_LIMIT_MARGIN = 100

# Columns of the results CSV, one row per episode.
FIELDS = [
    "seed",
    "reward",
    "steps",
    "wall_seconds",
    "end_reason",
    "furthest_stage",
    "stage_entered_at",
    "first_obtained",
    "log_gain_steps",
    "controller_failures",
    "final_inventory",
    "gained",
    "stage_steps",
    "stage_gained",
    "water",
    "table_place",
    "drop_in",
    "descent",
]


class EpisodeStats(gym.Wrapper):
    """
    Records what happens in an episode.

    Sits directly on the MineRL environment, so it sees every step from both
    the learned policy and the controller: total reward, step count, when each
    item was first obtained, the step of every log gained, and how many of each
    item were gained in total (counted as they arrive, so a death, which empties
    the inventory, doesn't erase them).
    """

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)

        self.total_reward = 0.0
        self.steps = 0
        self.got_diamond = False
        self.first_obtained = {}
        self.log_gain_steps = []
        self.gained = {}
        self._last_inventory = inventory_snapshot(obs)

        return obs

    def step(self, action):
        obs, reward, done, info = self.env.step(action)

        self.steps += 1
        self.total_reward += float(reward)

        if reward >= DIAMOND_REWARD:
            self.got_diamond = True

        inventory = inventory_snapshot(obs)

        for item, count in inventory.items():
            if count > self._last_inventory.get(item, 0):
                self.first_obtained.setdefault(item, self.steps)
                self.gained[item] = self.gained.get(item, 0) + count - self._last_inventory.get(item, 0)

                if item == "log":
                    self.log_gain_steps.append(self.steps)

        self._last_inventory = inventory

        return obs, reward, done, info


class VideoRecorder(gym.Wrapper):
    """
    Saves every episode as <video_dir>/seed<N>.mp4.

    Each frame is the agent's 64x64 view enlarged 4x, labelled with the step,
    the current stage and the reward so far. It sits below the policy and the
    controller, so it records both.
    """

    def __init__(self, env, video_dir, chop_logs, scale=4):
        super().__init__(env)

        self.video_dir = video_dir
        self.chop_logs = chop_logs
        self.scale = scale

        self._seed = None
        self._writer = None
        self._steps = 0
        self._reward = 0.0

        os.makedirs(video_dir, exist_ok=True)

    def seed(self, seed=None):
        self._seed = seed
        return self.env.seed(seed)

    def reset(self, **kwargs):
        import cv2

        self._close_writer()
        obs = self.env.reset(**kwargs)

        size = 64 * self.scale

        path = os.path.join(
            self.video_dir,
            "seed{}.mp4".format(self._seed),
        )

        self._writer = cv2.VideoWriter(
            path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            20,
            (size, size),
        )

        self._steps = 0
        self._reward = 0.0
        self._write(obs)

        return obs

    def step(self, action):
        obs, reward, done, info = self.env.step(action)

        self._steps += 1
        self._reward += float(reward)
        self._write(obs)

        return obs, reward, done, info

    def _write(self, obs):
        import cv2

        # MineRL images are RGB; OpenCV writes BGR.
        bgr = np.ascontiguousarray(obs["pov"][:, :, ::-1])

        frame = cv2.resize(
            bgr,
            None,
            fx=self.scale,
            fy=self.scale,
            interpolation=cv2.INTER_NEAREST,
        )

        stage = stages.current_stage(
            inventory_snapshot(obs),
            self.chop_logs,
        )

        text = "step {}  {}  r={:g}".format(self._steps, stage, self._reward)

        # White text with a black outline, readable on any background.
        for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(
                frame,
                text,
                (4, 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                thickness,
            )

        self._writer.write(frame)

    def _close_writer(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def close(self):
        self._close_writer()
        return self.env.close()


def wrap_env(base_env, max_steps, video_dir=None, chop_logs=5):
    """
    Wrap a MineRL environment and return:

        policy_env:
            Discrete-action environment used by the learned policies.

        raw:
            Wrapper that stores the complete raw observation; the controller
            sends its dictionary actions through it.

        stats:
            EpisodeStats for the current episode.

    With video_dir, every episode is also saved as video_dir/seed<N>.mp4.
    """

    env = gym.wrappers.TimeLimit(base_env, max_steps)

    if video_dir:
        env = VideoRecorder(env, video_dir, chop_logs)

    stats = EpisodeStats(env)
    raw = PovOnlyObservation(stats)

    policy_env = ActionShaping(
        raw,
        always_attack=True,
    )

    return policy_env, raw, stats


def make_env(config):
    """
    Build the MineRL evaluation environment from the config.
    """

    # Importing minerl registers the MineRL environments with gym.
    import minerl  # noqa: F401

    start = config.get("START", "spawn")

    if start == "spawn":
        # .env drops gym's default time limit; wrap_env sets ours.
        base_env = gym.make(config["ENV"]).env
    else:
        # MineRLObtainDiamond-v0 with another starting inventory (start_envs.py).
        from start_envs import make_start_env
        base_env = make_start_env(start)

    return wrap_env(
        base_env,
        config["MAX_EPISODE_LEN"],
        config.get("RECORD_VIDEO_DIR"),
        config["CHOP_LOGS"],
    )


class StageTally:
    """
    Steps taken and items gained in each stage, summed over all its visits.

    Call switch(stage) whenever the loop reads the stage, and switch(None) at
    the end of the episode. For example, blocks mined per step in find_iron =
    its cobblestone, stone, dirt, coal and iron ore gained / its steps.
    """

    def __init__(self, stats):
        self.stats = stats
        self.steps = {}
        self.gained = {}
        self._stage = None
        self._steps_at = 0
        self._gained_at = {}

    def switch(self, stage):
        """
        Add what happened since the last switch to the stage running until now,
        then start counting for `stage`.
        """

        steps = self.stats.steps - self._steps_at

        if self._stage is not None and steps > 0:
            self.steps[self._stage] = self.steps.get(self._stage, 0) + steps
            gains = self.gained.setdefault(self._stage, {})

            for item, total in self.stats.gained.items():
                new = total - self._gained_at.get(item, 0)

                if new > 0:
                    gains[item] = gains.get(item, 0) + new

        self._stage = stage
        self._steps_at = self.stats.steps
        self._gained_at = dict(self.stats.gained)


def read_stage(raw, config):
    """
    The current stage, according to the latest inventory.
    """

    return stages.current_stage(
        inventory_snapshot(raw.last_raw_observation),
        config["CHOP_LOGS"],
    )


def run_learned(stage, agent, policy_env, raw, config):
    """
    Run a learned policy until the inventory shows a different stage for
    HANDOFF_CONFIRM_STEPS steps in a row.

    Returns "complete", "env_done" (the environment ended the episode) or
    "budget" (the stage ran out of steps).
    """

    agent.reset()

    # Attack is held on every step in ALWAYS_ATTACK_STAGES...
    policy_env.always_attack = stage in config.get("ALWAYS_ATTACK_STAGES", ("chop",))

    # ...except, where an up limit is set, while looking steeply up
    # (mining overhead drops sand and gravel on the agent).
    policy_env.up_limit = config.get("ATTACK_UP_LIMIT", {}).get(stage)

    # The controller has just leveled the camera.
    policy_env.pitch = 0.0

    obs = raw.last_raw_observation["pov"]
    steps_in_new_stage = 0

    for i in range(config["STAGE_BUDGET"][stage]):
        if stage == "chop":
            if i == 0:
                config["CHOP_LOGS"] = config.get("CHOP_LOGS_FULL", config["CHOP_LOGS"])
            for at, need in config.get("CHOP_LOGS_RELAX", []):
                if i == at:
                    config["CHOP_LOGS"] = need
        action = agent.get_action(obs)
        obs, _, done, _ = policy_env.step(action)

        if done:
            return "env_done"

        if read_stage(raw, config) != stage:
            steps_in_new_stage += 1
        else:
            steps_in_new_stage = 0

        if steps_in_new_stage >= config["HANDOFF_CONFIRM_STEPS"]:
            return "complete"

    return "budget"


def describe_env_end(end_reason, stats, config):
    """
    When the environment ended the episode itself, say why: a diamond, the
    time limit (see TIME_LIMIT_MARGIN), or otherwise a death.
    """

    if end_reason != "env_done":
        return end_reason

    if stats.got_diamond:
        return "diamond"

    if stats.steps >= config["MAX_EPISODE_LEN"] - TIME_LIMIT_MARGIN:
        return "time limit"

    return "died"


def run_episode(seed, policies, policy_env, raw, stats, config, log=print):
    """
    Play one episode on one seed and return its record (one CSV row).
    """

    policy_env.seed(seed)
    policy_env.reset()

    # The clock stamps water checks with the episode step (= video frame).
    controller = ScriptController(raw, raw, log=log, clock=lambda: stats.steps)
    start_time = time.time()

    # Stage -> step at which it was first reached.
    stage_entered_at = {}

    # Scripted stage -> number of failed tries.
    controller_failures = {}

    # Steps and items gained per stage.
    tally = StageTally(stats)

    end_reason = None

    while True:
        stage = read_stage(raw, config)
        tally.switch(stage)

        if stage not in stage_entered_at:
            stage_entered_at[stage] = stats.steps
            log("  step {:>5}: {}".format(stats.steps, stage))

        if stage in stages.LEARNED:
            agent = policies.get(stage)

            if agent is None:
                end_reason = "no policy for " + stage
                break

            controller.prepare_learned(stage)

            if controller.done:
                result = "env_done"
            else:
                result = run_learned(stage, agent, policy_env, raw, config)

            if result == "env_done":
                end_reason = "env_done"
                break

            if result == "budget":
                end_reason = "budget used up in " + stage
                break

        else:
            finished = controller.run(stage)

            if controller.done:
                end_reason = "env_done"
                break

            # A scripted stage counts as failed if it said so, or if the
            # inventory still shows the same stage afterwards.
            if not finished or read_stage(raw, config) == stage:
                controller_failures[stage] = controller_failures.get(stage, 0) + 1

                if controller_failures[stage] >= config["MAX_CONTROLLER_FAILS"]:
                    end_reason = "controller failed in {}: {}".format(
                        stage,
                        controller.last_failure,
                    )
                    break

    tally.switch(None)
    end_reason = describe_env_end(end_reason, stats, config)

    return {
        "seed": seed,
        "reward": stats.total_reward,
        "steps": stats.steps,
        "wall_seconds": round(time.time() - start_time, 1),
        "end_reason": end_reason,
        "furthest_stage": max(stage_entered_at, key=stages.stage_index),
        "stage_entered_at": stage_entered_at,
        "first_obtained": stats.first_obtained,
        "log_gain_steps": stats.log_gain_steps,
        "controller_failures": controller_failures,
        "final_inventory": inventory_snapshot(raw.last_raw_observation),
        "gained": stats.gained,
        "stage_steps": tally.steps,
        "stage_gained": tally.gained,
        "water": controller.water,
        "table_place": controller.table_place,
        "drop_in": controller.drop_ins,
        "descent": controller.descents,
    }


def to_csv_row(record):
    """
    Dicts and lists are stored as JSON text, so each episode stays one CSV row.
    """

    row = {}

    for key, value in record.items():
        if isinstance(value, (dict, list)):
            row[key] = json.dumps(value)
        else:
            row[key] = value

    return row


def evaluate(seeds, policies, env_stack, config, csv_path, log=print):
    """
    Play one episode per seed, write each to the CSV as soon as it finishes,
    then print a summary.
    """

    policy_env, raw, stats = env_stack
    records = []

    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        writer.writeheader()

        for episode_number, seed in enumerate(seeds, start=1):
            log("Episode {}/{} (seed {})".format(episode_number, len(seeds), seed))

            record = run_episode(
                seed,
                policies,
                policy_env,
                raw,
                stats,
                config,
                log=log,
            )

            log("  -> reward {reward}, {steps} steps, {end_reason}".format(**record))
            records.append(record)

            writer.writerow(to_csv_row(record))
            csv_file.flush()

    summarize(records, log)
    return records


def summarize(records, log=print):
    """
    Print the mean reward and how often each stage was reached.
    """

    episodes = len(records)

    if episodes == 0:
        return

    total_reward = 0.0
    for record in records:
        total_reward += record["reward"]

    log("\n{} episodes, mean reward {:.1f}".format(episodes, total_reward / episodes))

    for stage in stages.ORDER:
        reached = 0
        for record in records:
            if stage in record["stage_entered_at"]:
                reached += 1

        log("  reached {:<13} {:>5.1%}".format(stage, reached / episodes))

    diamonds = 0
    for record in records:
        if record["end_reason"] == "diamond":
            diamonds += 1

    log("  diamond             {:>5.1%}".format(diamonds / episodes))
