import time


CONFIG = {
    "TRAIN_TIMESTEPS": 2_000_000,
    "TRAIN_ENV": "MineRLTreechop-v0",
    "TRAIN_MODEL_NAME": "potato",
    "TEST_MODEL_NAME": "potato",
    "BC_MODEL_NAME": "another_potato.pth",
    "TEST_EPISODES": 5,
    "MAX_TEST_EPISODE_LEN": 18_000,
    "TREECHOP_STEPS": 4_000,
    "RECORD_TRAINING_VIDEOS": False,
    "RECORD_TEST_VIDEOS": False,
    "MIN_LOGS_FOR_HANDOFF": 3,
    "ADAPTIVE_HANDOFF": True,
    "AGENT_TYPE": "ppo",
    "DEVICE": "cuda",

}

EXPERIMENT_NAME = f"ppo_{int(time.time())}"
