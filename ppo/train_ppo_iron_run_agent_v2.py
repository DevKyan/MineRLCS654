"""
Entry point for the staged MineRL agent. Run it from this folder.

  Evaluate (writes results/<name>.csv, one row per episode, same seeds every run):
    python run_agent.py test --name best
    python run_agent.py test --name stock_bc --chop bc:../standalone/another_potato.pth --find-iron none
    python run_agent.py test --name ppo --chop ppo:../standalone/potato --find-iron none
    python run_agent.py test --name look --seed-start 7 --episodes 1 --video videos/look
    python run_agent.py test --name iron_test --start find_iron --episodes 60

  Train PPO for the chop stage (the team's baseline training, MineRLTreechop-v0):
    python run_agent.py train-ppo --model-name potato_v2

  Train macro PPO for find_iron (macros.py, reward.py, iron_env.py), then evaluate it:
    python run_agent.py train-ppo-iron --model-name iron_ppo --init bc
    python run_agent.py test --name iron_ppo_200k --start find_iron --episodes 30 \
        --find-iron macro:models/iron_ppo/iron_ppo/iron_ppo_200000_steps.zip
    python run_agent.py test --name macro_random --start find_iron --episodes 30 --find-iron macro:random

GO/NO-GO GATE for train-ppo-iron (decided before training; do not tune past it):
  At ~200k env steps (primitive Minecraft steps, not macro decisions), evaluate that
  checkpoint on 30 episodes with --start find_iron, seeds 0-29, with the same settings
  and step budget as the macro:random baseline (results/macro_random.csv).
    Pass:      find_iron iron ore >= 0.17 per 1000 find_iron steps (the top of macro:random's
               95% interval, 0.06-0.17; its rate is 0.10, equal to the BC reference)
               OR >= 22 of 30 episodes with at least one iron ore (macro:random: 15/30).
               Otherwise stop and report.
    Reported, not pass/fail: deaths (macro:random 14/30), episodes reaching 3 iron ore
               (5/30), find_iron blocks / 1000 steps (24.2).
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
    "CHOP_LOGS_RELAX": [],  # off for COMPARE_PLAN (v2 had [(2500, 5), (3500, 4)])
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

    # Macro PPO for find_iron (train-ppo-iron). Steps are primitive env steps.
    "PPO_IRON": {
        "ENV_STEPS": 200_000,           # go/no-go gate point (see the top of this file)
        "EPISODE_STEPS": 3_000,         # policy steps per training episode
        "SEED_START": 10_000,           # training seeds; evaluation uses 0-49
        "N_STEPS": 128,                 # macros per rollout (~40 updates by 200k steps)
        "BATCH_SIZE": 64,
        "N_EPOCHS": 4,
        "LEARNING_RATE": 2.5e-4,        # policy/value heads
        "ENCODER_LEARNING_RATE": 1e-4,  # NatureCNN encoder
        "ENT_COEF": 0.01,
        "GAMMA": 0.99,                  # per macro
        # --init bc: encoder trained on the same kind of frames the policy sees.
        "BC_ENCODER": {"off": "models/iron_all.pth",          # --brighten off
                       "on": "models/iron_all_bright.pth"},   # --brighten on

        "CHECKPOINT_EVERY": 25_000,
        "SAVE_DIR": "models/iron_ppo",
        "DEVICE": "auto",
        "BRIGHTEN": True,               # fixed levels+gamma on the policy's POV (macros.brighten)
    },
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

    from agents import create_policies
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
    config["PREFIND_CONTROLLER"] = args.prefind_controller

    if args.prefind_controller != "team":
        print("Scripted stages: {} controller ({})".format(
            args.prefind_controller,
            {"water_safe2": "controllers_water2.py", "water_safe3": "controllers_water3.py",
             "stall_safe": "controllers_stall.py"}.get(
                args.prefind_controller, "controllers_water.py")))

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


def train_ppo_iron(args):
    """
    Train macro PPO on find_iron (iron_env.FindIronMacroEnv), stopping after
    --env-steps primitive steps. See the go/no-go gate at the top of this file.
    """

    # Stable-Baselines3 must be imported before minerl, or model.save fails.
    from stable_baselines3.common.vec_env import DummyVecEnv
    from iron_policy import FlatDictExtractor, IronPPO, MacroStatsCallback, load_bc_encoder
    from iron_env import FindIronMacroEnv

    settings = dict(config["PPO_IRON"])
    if args.n_steps:
        settings["N_STEPS"] = args.n_steps
        settings["BATCH_SIZE"] = min(settings["BATCH_SIZE"], args.n_steps)
    if args.episode_steps:
        settings["EPISODE_STEPS"] = args.episode_steps
    save_dir = Path(settings["SAVE_DIR"]) / args.model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("logs") / "iron_ppo"
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        model, env, encoder_file, start_env_steps, seed_start = resume_ppo_iron(
            args, settings, log_dir, DummyVecEnv, FindIronMacroEnv, IronPPO)
    else:
        model, env, encoder_file = new_ppo_iron(
            args, settings, log_dir, DummyVecEnv, FindIronMacroEnv, IronPPO,
            FlatDictExtractor, load_bc_encoder)
        start_env_steps = 0
        seed_start = args.seed_start

    callback = MacroStatsCallback(
        env_steps=args.env_steps,
        checkpoint_every=settings["CHECKPOINT_EVERY"],
        save_dir=str(save_dir),
        name=args.model_name,
        episodes_csv=str(log_dir / "{}_episodes.csv".format(args.model_name)),
        extra={"init": model.encoder_init, "encoder_file": encoder_file, "brighten": model.brighten,
               "depth_feature": bool(getattr(model, "depth_feature", False)),
               "survive_pickaxe": args.survive_pickaxe == "on",
               "episode_steps": settings["EPISODE_STEPS"], "resumed_from": args.resume or ""},
        start_env_steps=start_env_steps,
    )

    try:
        # Training stops in the callback after --env-steps primitive steps (a total,
        # counting the steps before a resume); total_timesteps (macro decisions) is
        # only an upper bound.
        model.learn(total_timesteps=args.env_steps, callback=callback,
                    tb_log_name=args.model_name, reset_num_timesteps=not args.resume)
        callback.record_progress()
        model.save(str(save_dir / "{}_final".format(args.model_name)))
        print("Saved", save_dir / "{}_final.zip".format(args.model_name))
    finally:
        try:
            env.close()
        except Exception:
            pass


def new_ppo_iron(args, settings, log_dir, DummyVecEnv, FindIronMacroEnv, IronPPO,
                 FlatDictExtractor, load_bc_encoder):
    """
    A fresh IronPPO model and its training env (the gate-run recipe).
    """

    if args.seed_start is None:
        args.seed_start = settings["SEED_START"]

    env = DummyVecEnv([lambda: FindIronMacroEnv(
        config,
        seed_start=args.seed_start,
        max_primitives=settings["EPISODE_STEPS"],
        brighten=args.brighten == "on",
        depth_feature=args.depth_feature == "on",
        survive_pickaxe=args.survive_pickaxe == "on",
    )])

    # By default a separate (lower) encoder rate is used only for a pretrained encoder;
    # --encoder-lr sets it explicitly (e.g. 1e-4 with --init random, to match the gate
    # run's learning rates exactly in the ablation).
    encoder_scale = 1.0
    if args.encoder_lr is not None:
        encoder_scale = args.encoder_lr / settings["LEARNING_RATE"]
    elif args.init == "bc":
        encoder_scale = settings["ENCODER_LEARNING_RATE"] / settings["LEARNING_RATE"]
    IronPPO.encoder_lr_scale = encoder_scale

    model = IronPPO(
        "MlpPolicy",
        env,
        n_steps=settings["N_STEPS"],
        batch_size=settings["BATCH_SIZE"],
        n_epochs=settings["N_EPOCHS"],
        learning_rate=settings["LEARNING_RATE"],
        ent_coef=settings["ENT_COEF"],
        gamma=settings["GAMMA"],
        policy_kwargs=dict(features_extractor_class=FlatDictExtractor),
        device=args.device,
        verbose=1,
        seed=args.seed_start,
        tensorboard_log=str(log_dir / "tb"),
    )
    model.encoder_lr_scale = encoder_scale     # saved with the model
    model.brighten = args.brighten == "on"     # saved with the model; MacroAgent reads it
    model.depth_feature = args.depth_feature == "on"   # likewise (macros.DepthTracker)
    model.survive_pickaxe = args.survive_pickaxe == "on"   # training-env setting, recorded only
    model.encoder_init = args.init

    encoder_file = None
    if args.init == "bc":
        encoder_file = settings["BC_ENCODER"][args.brighten]
        load_bc_encoder(model.policy.features_extractor, encoder_file)
        print("Encoder initialised from", encoder_file)
    else:
        print("Encoder initialised at random")
    model.encoder_file = encoder_file          # saved with the model

    print("Learning rate {} (encoder {}), n_steps {}, batch {}, epochs {}, brighten {}, "
          "depth feature {}, episode steps {}, survive pickaxe {}".format(
        settings["LEARNING_RATE"], settings["LEARNING_RATE"] * encoder_scale,
        settings["N_STEPS"], settings["BATCH_SIZE"], settings["N_EPOCHS"], args.brighten,
        args.depth_feature, settings["EPISODE_STEPS"], args.survive_pickaxe))

    return model, env, encoder_file


def resume_ppo_iron(args, settings, log_dir, DummyVecEnv, FindIronMacroEnv, IronPPO):
    """
    Load a train-ppo-iron model to continue it: same weights, optimizer state, learning
    rates (encoder and heads), rollout settings and step counter. Its brighten setting and
    encoder init must match the command line. Env steps and the next training seed come
    from the model (saved since --resume existed) or from --start-env-steps / --seed-start.
    """

    import zipfile, json as _json
    with zipfile.ZipFile(args.resume) as z:
        data = _json.loads(z.read("data").decode())
    saved_brighten = data.get("brighten")
    saved_init = data.get("encoder_init")
    saved_depth = bool(data.get("depth_feature", False))
    if saved_depth != (args.depth_feature == "on"):
        raise SystemExit("{} was trained with depth feature {}; got --depth-feature {}".format(
            args.resume, "on" if saved_depth else "off", args.depth_feature))
    if saved_brighten is not None and saved_brighten != (args.brighten == "on"):
        raise SystemExit("{} was trained with brighten {}; got --brighten {}".format(
            args.resume, saved_brighten, args.brighten))
    if saved_init is not None and saved_init != args.init:
        raise SystemExit("{} was trained with --init {}; got --init {}".format(
            args.resume, saved_init, args.init))

    start_env_steps = args.start_env_steps if args.start_env_steps is not None else data.get("env_steps")
    seed_start = args.seed_start if args.seed_start is not None else data.get("next_seed")
    if start_env_steps is None or seed_start is None:
        raise SystemExit("{} has no saved env-step count / next seed (saved before --resume existed): "
                         "pass --start-env-steps and --seed-start".format(args.resume))

    env = DummyVecEnv([lambda: FindIronMacroEnv(
        config,
        seed_start=seed_start,
        max_primitives=settings["EPISODE_STEPS"],
        brighten=args.brighten == "on",
        depth_feature=args.depth_feature == "on",
        survive_pickaxe=args.survive_pickaxe == "on",
    )])

    model = IronPPO.load(args.resume, env=env, device=args.device,
                         tensorboard_log=str(log_dir / "tb"))

    # Loading re-seeds the env with the model's original seed; continue the seeds instead.
    env.envs[0].next_seed = seed_start

    # The zip holds the last observation of the old run; without this, learn() would step
    # the new env without resetting it (SB3 skips the reset when continuing the counter).
    model._last_obs = None

    groups = [(g["lr"], g.get("lr_scale")) for g in model.policy.optimizer.param_groups]
    print("Resumed {}: {} macro decisions, {} env steps, next training seed {}".format(
        args.resume, model.num_timesteps, start_env_steps, seed_start))
    print("Learning-rate groups (lr, scale): {} | n_steps {}, batch {}, epochs {}, brighten {}, "
          "encoder {} ({})".format(groups, model.n_steps, model.batch_size, model.n_epochs,
                                   model.brighten, model.encoder_init, model.encoder_file))

    return model, env, model.encoder_file, start_env_steps, seed_start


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
        help="policy for chop: bc:<path> or ppo:<path>",
    )
    test_parser.add_argument(
        "--find-iron",
        help="policy for find_iron (or none)",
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
             "so every episode digs, crafts a stone pickaxe and runs find_iron",
    )
    test_parser.add_argument(
        "--prefind-controller",
        choices=("team", "water_safe", "water_safe2", "water_safe3", "stall_safe"),
        default="team",
        help="controller for the scripted stages: team (controllers.py, default) or "
             "water_safe (controllers_water.py: leaves water before digging / placing) or "
             "water_safe2 (controllers_water2.py: same detection, scan-and-swim escape) or "
             "water_safe3 (controllers_water3.py: scan, then a fixed move toward the best heading) or "
             "stall_safe (controllers_stall.py: get_stone stall recovery)",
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

    # python run_agent.py train-ppo-iron ...
    iron_parser = commands.add_parser(
        "train-ppo-iron",
        help="train macro PPO for find_iron (--start find_iron episodes)",
    )
    iron_parser.add_argument(
        "--model-name",
        default="iron_ppo",
        help="checkpoints go to {}/<model-name>/".format(config["PPO_IRON"]["SAVE_DIR"]),
    )
    iron_parser.add_argument(
        "--init",
        choices=("bc", "random"),
        default="bc",
        help="encoder initialisation: bc ({} with --brighten on, {} with off) or random".format(
            config["PPO_IRON"]["BC_ENCODER"]["on"], config["PPO_IRON"]["BC_ENCODER"]["off"]),
    )
    iron_parser.add_argument(
        "--env-steps",
        type=int,
        default=config["PPO_IRON"]["ENV_STEPS"],
        help="stop after this many primitive env steps (default: the gate, 200k)",
    )
    iron_parser.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help="first training seed (default {}; with --resume, the model's saved next seed)".format(
            config["PPO_IRON"]["SEED_START"]),
    )
    iron_parser.add_argument(
        "--encoder-lr",
        type=float,
        help="encoder learning rate (default: {} with --init bc, the main rate {} with --init random)".format(
            config["PPO_IRON"]["ENCODER_LEARNING_RATE"], config["PPO_IRON"]["LEARNING_RATE"]),
    )
    iron_parser.add_argument(
        "--resume",
        metavar="ZIP",
        help="continue a train-ppo-iron model (weights, optimizer, learning rates, step "
             "counter); --env-steps is then the total including the steps already done",
    )
    iron_parser.add_argument(
        "--start-env-steps",
        type=int,
        help="with --resume: env steps already done (for models saved before --resume "
             "existed; newer models store it)",
    )
    iron_parser.add_argument(
        "--device",
        default=config["PPO_IRON"]["DEVICE"],
    )
    iron_parser.add_argument(
        "--brighten",
        choices=("on", "off"),
        default="on" if config["PPO_IRON"]["BRIGHTEN"] else "off",
        help="brighten the policy's POV (fixed levels + gamma, macros.brighten); saved "
             "with the model and used again at evaluation",
    )
    iron_parser.add_argument(
        "--depth-feature",
        choices=("on", "off"),
        default="off",
        help="add the depth proxy to the observation (macros.DepthTracker: completed "
             "stair_down minus stair_up macros, and steps in find_iron); saved with the "
             "model and used again at evaluation",
    )
    iron_parser.add_argument(
        "--survive-pickaxe",
        choices=("on", "off"),
        default="off",
        help="A2: a worn-out pickaxe does not end the training episode; the controller "
             "re-crafts it (reward paused) and a new find_iron visit starts, as in "
             "evaluation; --episode-steps then counts policy steps across visits",
    )
    iron_parser.add_argument(
        "--n-steps",
        type=int,
        help="override macros per rollout (for smoke tests; default {})".format(
            config["PPO_IRON"]["N_STEPS"]),
    )
    iron_parser.add_argument(
        "--episode-steps",
        type=int,
        help="override policy steps per training episode (default {})".format(
            config["PPO_IRON"]["EPISODE_STEPS"]),
    )
    iron_parser.set_defaults(run=train_ppo_iron)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
