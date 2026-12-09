"""
Entry point for the staged MineRL agent. Run it from this folder.

  Evaluate (writes results/<name>.csv, one row per episode, same seeds every run):
    python run_agent.py test --name best
    python run_agent.py test --name stock_bc --chop bc:../standalone/another_potato.pth --find-iron none
    python run_agent.py test --name ppo --chop ppo:../standalone/potato --find-iron none
    python run_agent.py test --name look --seed-start 7 --episodes 1 --video videos/look
    python run_agent.py test --name iron_test --start find_iron --episodes 60
    python run_agent.py test --name diamond_test --start find_diamond --find-diamond bc:models/diamond_all.pth --episodes 30
    python run_agent.py test --name iron_ppo_200k --start find_iron --episodes 30 \
        --find-iron macro:models/iron_ppo/iron_ppo/iron_ppo_final.zip   (macro PPO, macro_agent.py)

  Train PPO for the chop stage (the team's baseline training, MineRLTreechop-v0):
    python run_agent.py train-ppo --model-name potato_v2
"""

import argparse
import csv
import time
from pathlib import Path

from start_envs import START_CHOICES

# Stock weights stay in the team's standalone/ folder (not duplicated here):
#   ../standalone/another_potato.pth   stock BC chop policy
#   ../standalone/potato.zip           PPO chop policy
config = {
    # Environment
    "ENV": "MineRLObtainDiamond-v0",
    "MAX_EPISODE_LEN": 18_000,          # competition setting

    # Evaluation
    "EPISODES": 50,
    "SEED_START": 0,
    "RESULTS_DIR": "results",
    "RECORD_VIDEO_DIR": None,           # set with --video DIR
    "DEVICE": "cpu",
    "BC_TEMPERATURE": 1.0,              # below 1 = sharper BC action choice (fewer random turns)
    "START": "spawn",                   # starting inventory (start_envs.py); set with --start

    # Stages
    "CHOP_LOGS": 6,                     # logs' worth of wood before crafting starts
    "HANDOFF_CONFIRM_STEPS": 5,         # the stage must change for this many steps in a row
    "CHOP_LOGS_RELAX": [(2500, 5), (3500, 4)],  # (chop step, logs accepted from then on)
    "MAX_CONTROLLER_FAILS": 2,          # tries per scripted stage before the episode ends
    "STAGE_BUDGET": {                   # steps per visit to each learned stage
        "chop": 4_000,
        "find_iron": 8_000,
        "find_diamond": 12_000,
    },

    # Attack is held on every step in these stages...
    "ALWAYS_ATTACK_STAGES": ["chop", "find_iron", "find_diamond"],

    # ...except underground while the camera points more than this many degrees up.
    "ATTACK_UP_LIMIT": {
        "find_iron": 45,
        "find_diamond": 45,
    },

    # Learned policies, one per learned stage (see agents.py for the format).
    "POLICIES": {
        "chop": "bc:models/chop_all.pth",
        "find_iron": "bc:models/iron_all.pth",
        "find_diamond": None,
    },

    # PPO training (train-ppo)
    "PPO_TRAIN_ENV": "MineRLTreechop-v0",
    "PPO_TRAIN_TIMESTEPS": 2_000_000,   # about 8 hours at 70 steps/s
}


def completed_episodes(csv_path):
    """
    Number of episodes already written to a results CSV (0 if it doesn't exist).
    """

    if not csv_path.exists():
        return 0

    with open(csv_path, newline="") as csv_file:
        return sum(1 for _ in csv.DictReader(csv_file))


def test(args):
    """
    Run the staged evaluation and write results/<name>.csv.
    """

    from macro_agent import create_policies   # agents.create_policies plus "macro:" specs
    from evaluation import evaluate, make_env

    # Command-line options override the config.
    if args.chop is not None:
        config["POLICIES"]["chop"] = args.chop

    if args.find_iron is not None:
        config["POLICIES"]["find_iron"] = args.find_iron

    if args.find_diamond is not None:
        config["POLICIES"]["find_diamond"] = args.find_diamond

    config["CHOP_LOGS"] = args.chop_logs
    config["CHOP_LOGS_FULL"] = args.chop_logs
    config["DEVICE"] = args.device
    config["BC_TEMPERATURE"] = args.temperature
    config["START"] = args.start

    if args.start != "spawn":
        print("Start: {} (starting inventory from start_envs.py)".format(args.start))

    if args.video:
        config["RECORD_VIDEO_DIR"] = args.video
        print("Saving each episode as {}/seed<N>.mp4".format(args.video))

    results_dir = Path(config["RESULTS_DIR"])
    results_dir.mkdir(exist_ok=True)

    name = args.name or "staged_{}".format(int(time.time()))
    csv_path = results_dir / "{}.csv".format(name)

    if args.skip_existing and completed_episodes(csv_path) >= args.episodes:
        print("{} already has {} episodes; skipping".format(csv_path, completed_episodes(csv_path)))
        return

    env_stack = make_env(config)
    policy_env = env_stack[0]

    policies = create_policies(policy_env, config)
    print("Policies:", config["POLICIES"], "| BC temperature:", config["BC_TEMPERATURE"])

    seeds = list(range(args.seed_start, args.seed_start + args.episodes))

    try:
        evaluate(seeds, policies, env_stack, config, csv_path)
    finally:
        # MineRL can raise on close; the environment still closes.
        try:
            policy_env.close()
        except Exception:
            pass

    print("Results written to", csv_path)


def train_ppo(args):
    """
    Train PPO on MineRLTreechop-v0 (the team's baseline training).
    """

    # Stable-Baselines3 must be imported before minerl, or model.save fails.
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    import gym
    import minerl  # noqa: F401
    from env_components import ActionShaping, PovOnlyObservation

    run_name = "ppo_{}".format(int(time.time()))

    def make_training_env():
        env = gym.make(config["PPO_TRAIN_ENV"])
        env = PovOnlyObservation(env)
        env = ActionShaping(env, always_attack=True)
        return gym.wrappers.RecordEpisodeStatistics(env)

    env = DummyVecEnv([make_training_env])

    model = PPO(
        "CnnPolicy",
        env,
        verbose=1,
        tensorboard_log="runs/" + run_name,
    )

    model.learn(total_timesteps=args.timesteps)
    model.save(args.model_name)
    print("Saved", args.model_name + ".zip")

    try:
        env.close()
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    commands = parser.add_subparsers(dest="command")
    commands.required = True

    # python run_agent.py test ...
    test_parser = commands.add_parser(
        "test",
        help="staged evaluation on MineRLObtainDiamond-v0",
    )
    test_parser.add_argument(
        "--name",
        help="results are written to results/<name>.csv",
    )
    test_parser.add_argument(
        "--chop",
        help="policy for chop: bc:<path> or ppo:<path> (or none)",
    )
    test_parser.add_argument(
        "--find-iron",
        help="policy for find_iron: bc:<path>, macro:<zip> or macro:random (or none)",
    )
    test_parser.add_argument(
        "--find-diamond",
        help="policy for find_diamond (or none)",
    )
    test_parser.add_argument(
        "--episodes",
        type=int,
        default=config["EPISODES"],
    )
    test_parser.add_argument(
        "--seed-start",
        type=int,
        default=config["SEED_START"],
    )
    test_parser.add_argument(
        "--chop-logs",
        type=int,
        default=config["CHOP_LOGS"],
    )
    test_parser.add_argument(
        "--device",
        default=config["DEVICE"],
    )
    test_parser.add_argument(
        "--temperature",
        type=float,
        default=config["BC_TEMPERATURE"],
        help="BC sampling temperature (default 1.0; below 1 is sharper)",
    )
    test_parser.add_argument(
        "--start",
        choices=START_CHOICES,
        default=config["START"],
        help="spawn: normal start (default); find_iron: start with the wood tools, "
             "so every episode digs, crafts a stone pickaxe and runs find_iron; "
             "find_diamond: start with an iron pickaxe, dig to bedrock, run find_diamond",
    )
    test_parser.add_argument(
        "--video",
        metavar="DIR",
        help="save each episode as DIR/seed<N>.mp4 (agent view x4, with step, stage, reward)",
    )
    test_parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="do nothing if results/<name>.csv already has --episodes rows",
    )
    test_parser.set_defaults(run=test)

    # python run_agent.py train-ppo ...
    ppo_parser = commands.add_parser(
        "train-ppo",
        help="train PPO on MineRLTreechop-v0",
    )
    ppo_parser.add_argument(
        "--model-name",
        default="potato_v2",
        help="saved as <model-name>.zip",
    )
    ppo_parser.add_argument(
        "--timesteps",
        type=int,
        default=config["PPO_TRAIN_TIMESTEPS"],
    )
    ppo_parser.set_defaults(run=train_ppo)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
