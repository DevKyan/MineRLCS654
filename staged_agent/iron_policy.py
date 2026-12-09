"""
Stable-Baselines3 pieces for the find_iron macro policy (needs torch and SB3).

    FlatDictExtractor   splits the flat observation (macros.flatten_observation) back
                        into POV + extras: POV -> NatureCNN encoder (the BC network's
                        conv layers and first linear layer, 512 features), joined with
                        pitch, previous macro and inventory.
    load_bc_encoder     copies the encoder weights from a BC state_dict (iron_all.pth).
    IronPPO             PPO whose optimizer gives the encoder its own learning rate
                        (encoder_lr_scale x the main rate); survives save/load.
    MacroStatsCallback  logs macro-choice frequencies per rollout and one CSV row per
                        training episode; stops after `env_steps` primitive steps and
                        checkpoints every `checkpoint_every` primitive steps.

The policy and value heads (SB3's default MLP heads on top of the extractor) always
start random; only the encoder can come from BC.
"""

import csv
import json
import os

import numpy as np
import torch as th
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common import logger as sb3_logger
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import update_learning_rate

import macros
from bc_agent import NatureCNN

ENCODER_FEATURES = 512


class FlatDictExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        # Everything after the POV (pitch, previous macro, inventory, and the depth
        # features when --depth-feature is on), so older models keep their size.
        extras = int(observation_space.shape[0]) - macros.POV_SIZE
        super().__init__(observation_space, features_dim=ENCODER_FEATURES + extras)

        # Same layers (and parameter names) as the BC NatureCNN, minus its output layer.
        bc = NatureCNN(input_shape=(3, 64, 64), output_dim=1)
        self.cnn = bc.cnn
        self.linear = nn.Sequential(bc.linear[0], nn.ReLU())

    def forward(self, observations):
        pov, extras = macros.split_flat(observations)
        image = pov.permute(0, 3, 1, 2) / 255.0        # NHWC 0-255 -> NCHW 0-1, as in BC
        return th.cat([self.linear(self.cnn(image)), extras], dim=1)

    def encoder_parameters(self):
        return list(self.cnn.parameters()) + list(self.linear.parameters())


def load_bc_encoder(extractor, bc_path):
    """
    Copy cnn.* and linear.0.* from a BC NatureCNN state_dict into the extractor.
    """

    state = th.load(bc_path, map_location="cpu")

    if state["cnn.0.weight"].shape[1] != 3:
        raise ValueError("{} takes stacked frames; the macro policy uses one frame".format(bc_path))

    cnn = {k[len("cnn."):]: v for k, v in state.items() if k.startswith("cnn.")}
    linear = {k[len("linear.0."):]: v for k, v in state.items() if k.startswith("linear.0.")}

    extractor.cnn.load_state_dict(cnn)
    extractor.linear[0].load_state_dict(linear)


class IronPPO(PPO):
    """
    PPO with two parameter groups: the encoder at encoder_lr_scale x the learning
    rate, everything else at the learning rate.
    """

    encoder_lr_scale = 1.0

    def _setup_model(self):
        super()._setup_model()

        if self.encoder_lr_scale == 1.0:
            return

        policy = self.policy
        encoder = {id(p) for p in policy.features_extractor.encoder_parameters()}
        heads = [p for p in policy.parameters() if id(p) not in encoder]
        lr = self.lr_schedule(1)

        policy.optimizer = policy.optimizer_class(
            [
                {"params": policy.features_extractor.encoder_parameters(),
                 "lr": lr * self.encoder_lr_scale, "lr_scale": self.encoder_lr_scale},
                {"params": heads, "lr": lr, "lr_scale": 1.0},
            ],
            lr=lr,
            **policy.optimizer_kwargs
        )

    def _update_learning_rate(self, optimizers):
        lr = self.lr_schedule(self._current_progress_remaining)
        sb3_logger.record("train/learning_rate", lr)

        if not isinstance(optimizers, list):
            optimizers = [optimizers]

        for optimizer in optimizers:
            if all("lr_scale" in group for group in optimizer.param_groups):
                for group in optimizer.param_groups:
                    group["lr"] = lr * group["lr_scale"]
            else:
                update_learning_rate(optimizer, lr)


class MacroStatsCallback(BaseCallback):
    def __init__(self, env_steps, checkpoint_every, save_dir, name, episodes_csv,
                 log=print, extra=None, start_env_steps=0):
        super().__init__()
        self.extra = dict(extra or {})          # constant columns for every episode row
        self.env_steps = env_steps
        self.checkpoint_every = checkpoint_every
        self.save_dir = save_dir
        self.name = name
        self.episodes_csv = episodes_csv
        self.log = log

        # A resumed run continues the env-step count (and checkpoint numbering).
        self.primitives = start_env_steps
        self.next_checkpoint = (start_env_steps // checkpoint_every + 1) * checkpoint_every
        self.rollout_macros = np.zeros(macros.N_MACROS, dtype=np.int64)
        self.rollout_hazards = 0
        self.rollouts = 0
        self._csv_header_written = os.path.exists(episodes_csv)

    def record_progress(self):
        """
        Store the env-step count and the next training seed in the model, so a later
        --resume continues both.
        """

        self.model.env_steps = int(self.primitives)
        envs = getattr(self.training_env, "envs", None)
        if envs and hasattr(envs[0], "next_seed"):
            self.model.next_seed = int(envs[0].next_seed)

    def _save(self, tag):
        path = os.path.join(self.save_dir, "{}_{}".format(self.name, tag))
        self.record_progress()
        self.model.save(path)
        self.log("  saved {}.zip".format(path))

    def _on_step(self):
        for info in self.locals["infos"]:
            self.primitives += info.get("primitives", 0)
            self.rollout_macros[info["macro"]] += 1
            self.rollout_hazards += bool(info.get("hazard"))

            summary = info.get("episode_summary")
            if summary is not None:
                self._write_episode(summary)

        if self.primitives >= self.next_checkpoint:
            self._save("{}_steps".format(self.next_checkpoint))
            self.next_checkpoint += self.checkpoint_every

        if self.primitives >= self.env_steps:
            self.log("Reached {} env steps; stopping.".format(self.primitives))
            return False

        return True

    def _on_rollout_end(self):
        self.rollouts += 1
        total = max(1, self.rollout_macros.sum())
        fractions = self.rollout_macros / total

        for name, fraction in zip(macros.MACRO_NAMES, fractions):
            self.logger.record("macro/" + name, float(fraction))
        self.logger.record("macro/hazard_aborts", int(self.rollout_hazards))
        self.logger.record("macro/env_steps", int(self.primitives))

        self.log("rollout {} | env steps {} | macros {} | hazard aborts {}".format(
            self.rollouts, self.primitives,
            " ".join("{}={:.2f}".format(n, f) for n, f in zip(macros.MACRO_NAMES, fractions)),
            self.rollout_hazards))

        self.rollout_macros[:] = 0
        self.rollout_hazards = 0

    def _write_episode(self, summary):
        row = dict(summary, env_steps=self.primitives, **self.extra)
        row = {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()}

        with open(self.episodes_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if not self._csv_header_written:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow(row)

        self.log("episode {episode} (seed {seed}): {end}, {primitives} steps, "
                 "{blocks} blocks, {iron_ore} iron ore, return {return}".format(**summary))
