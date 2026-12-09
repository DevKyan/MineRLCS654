import minerl
import torch
import torch.optim as optim

from dqn_model import DQN

from collections import deque, namedtuple, Counter
import random

import cv2
import json
import math
import os
import pickle
import shutil
import numpy as np

from pathlib import Path

from action_maps import ACTION_MAPS, action_key


#----------------------------------Challenge Selection----------------------------------------------
# Change this ONE string to switch challenges. It is used as the gym env ID (test.py),
# the MineRL dataset name, and the dataset folder name next to this file.
# The action map (self.actions) must still suit the challenge's controls.
CHALLENGE_NAME = "MineRLTreechop-v0"

# Discrete action map from action_maps.ACTION_MAPS. It sets the DQN's output size, so
# weights / checkpoints from a run with a different map cannot be loaded.
ACTION_MAP_NAME = "TREECHOP_13_V2"

# The DQN's fc1 (64 * 4 * 4) only fits 64 x 64 frames, which also matches the expert recordings.
MODEL_RESOLUTION = (64, 64)

#----------------------------------Replay Record----------------------------------------------
# One entry in either replay buffer (expert or agent). Same layout for both sources.
#   pov, next_pov : uint8 RGB (64, 64, 3) before / after the recorded action
#   action_id     : discrete action ID that was actually taken
#   reward, done  : one-step reward; done = next_pov is a TRUE terminal (not a time-limit cut)
#   n_reward      : discounted sum of up to n_step_window rewards starting here
#   n_next_pov    : observation after the last action inside that window
#   n_steps       : actual window length (1..n_step_window), used as the bootstrap exponent
#   n_done        : the window reached a true terminal -> no n-step bootstrap
#   priority      : raw sampling priority (sampling probability uses priority ** alpha)
ReplayRecord = namedtuple(
    "ReplayRecord",
    ["pov", "action_id", "reward", "next_pov", "done",
     "n_reward", "n_next_pov", "n_steps", "n_done", "priority"],
)


class Agent_DQN():
    def __init__(self, env, args = None):
        """
        Initialize everything you need here.
        For example:
            paramters for neural network
            initialize Q net and target Q net
            parameters for repaly buffer
            parameters for q-learning; decaying epsilon-greedy
            ...
        """
        # Environment Steps: 453,496


        self.test_name  = getattr(args, "run_name", None) or "t1"
        self.enviorment_name = CHALLENGE_NAME

        self.action_map_name = ACTION_MAP_NAME
        # action_to_id: recorded MineRL action dict -> discrete action ID, or None if unsupported
        self.actions, self.action_to_id = ACTION_MAPS[self.action_map_name]
        self.num_actions = len(self.actions)

        # device settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Selected device: {self.device}")

        # seed every generator we use (their states are also saved in checkpoints)
        self.seed = getattr(args, "seed", 0) if args is not None else 0
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        # training variables
        self.warm_up_transitions = 1_000     # first online env steps: collect only, no online updates
        self.train_steps = 4                 # online env steps between optimizer updates
        self.weight_update_steps = 1_000     # optimizer updates between target-network copies


        self.train_budget = 1_000_000        # online env steps (warm-up steps count toward it)


        self.pretrain_budget = 100_000        # pretraining optimizer updates

        # training variables
        self.env = env
        self.gamma = .99
        self.learning_rate = .0001

        self.n_step_window = 3               # rewards summed by the n-step return

        self.margin = .8

        self.l2_weight = 0.00001

        # episilon dicates exploration randomness during training
        # linear decay from epsilon_start to epsilon_min over epsilon_decay_steps online env steps
        self.epsilon = 1
        self.epsilon_start = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay_steps = 100_000

        self.priority_epsilon = 0.001
        self.priority_alpha = 0.4
        self.priority_beta = 0.6             # current beta (fixed during pretraining)
        self.priority_beta_start = 0.6
        self.priority_beta_end = 1.0

        self.expert_priority_bonus = 1.0

        # new agent entries get the largest agent priority seen so far, so they are sampled soon
        self.agent_max_priority = 1.0

        self.agent_sample_size = 24
        self.agent_buffer = deque(maxlen= 300_000)


        self.expert_sample_size  = 8
        self.expert_buffer = deque(maxlen= 500_000)

        self.total_sample_size = self.agent_sample_size + self.expert_sample_size

        # progress counters (env steps and optimizer updates are tracked separately)
        self.phase = "pretrain"              # "pretrain" -> "online" -> "done"
        self.pretrain_updates_done = 0
        self.optimizer_updates = 0           # across both phases; drives target sync
        self.env_steps = 0                   # online environment steps
        self.episodes_completed = 0

        # consecutive transitions of the current episode that still wait for future steps
        self.pending_transitions = deque()
        self.expert_stats = {}

        # checkpointing (replay snapshots are large, so intervals are configurable)
        self.run_dir = Path(getattr(args, "run_dir", None) or
                            Path(__file__).resolve().parent / "runs" / self.test_name)
        self.pretrain_checkpoint_every = 2_000    # pretraining optimizer updates
        self.online_checkpoint_every = 50_000     # online env steps
        self.keep_last_checkpoints = 2

        self.pretrain_log_every = 500             # pretraining updates between loss prints
        self.online_log_every = 10                # online updates between loss prints

        # Online Q Net
        self.online_q_net = DQN(num_actions=self.num_actions).to(self.device)
        # Target Q Net
        self.target_q_net = DQN(num_actions=self.num_actions).to(self.device)

        # copy ONLINE_qnet nn weights over to TARGET_qnet nn
        self.target_q_net.load_state_dict(self.online_q_net.state_dict())
        self.target_q_net.eval()

        self.optimizer = optim.Adam(
            self.online_q_net.parameters(),
            lr=self.learning_rate
        )

        # Dataset path (resolved next to this file so the working directory does not matter)
        self.data_path = Path(__file__).resolve().parent / self.enviorment_name
        # Check specifically if it is a directory/folder
        if self.data_path.is_dir():
            print(f"Expert data directory: {self.data_path}")
        else:
            print(f"WARNING: expert data directory not found: {self.data_path}")

        # Load trained weights for evaluation
        if args is not None and getattr(args, "test_dqn", False):
            self.load_weights(args.weights)

    def make_action(self, observation,  test=True):
        """
        Return predicted action of your agent
        Input:
            observation: MineRL observation dict (or a raw RGB pov array)
        Return:
            action: int
                the predicted action ID from trained model
        """
        state = self.format_state(observation)

        with torch.no_grad():
            q_values = self.online_q_net(state)
            _, action = torch.max(q_values, dim=1)

        return action.item()


    def push(self, replay_record, buffer = 1 ):
        """ You can add additional arguments as you need.
        Push new data to buffer and remove the old one if the buffer is full.

        buffer = 1 -> agent buffer, anything else -> expert buffer
        """
        if buffer == 1:
            self.agent_buffer.append(replay_record)
        else:
            self.expert_buffer.append(replay_record)


    #----------------------------------Replay Sampling----------------------------------------------
    def sample_from_buffer(self, buffer, sample_size, source_share):
        """
        Prioritized sampling (with replacement) from ONE buffer.
        source_share is this buffer's fraction of the minibatch (24/32, 8/32, or 1.0),
        so the returned probabilities are the probabilities of the full mixed process.
        """
        priorities = np.fromiter((record.priority for record in buffer),
                                 dtype=np.float64, count=len(buffer))
        weights = priorities ** self.priority_alpha
        probabilities = weights / weights.sum()

        sample_indices = np.random.choice(len(buffer), size=sample_size, p=probabilities)

        samples = [(int(index), buffer[int(index)]) for index in sample_indices]
        overall_probabilities = source_share * probabilities[sample_indices]
        min_overall_probability = source_share * probabilities.min()

        return samples, overall_probabilities, min_overall_probability


    def replay_buffer(self, online = True):
        """
        Select a minibatch.
          online=False (pretraining): total_sample_size expert entries
          online=True               : agent_sample_size agent + expert_sample_size expert entries
        Returns a list of (sample_index, sample, importance_weight, is_expert).
        """
        if online:
            sources = [
                (self.agent_buffer, self.agent_sample_size, False),
                (self.expert_buffer, self.expert_sample_size, True),
            ]
        else:
            sources = [(self.expert_buffer, self.total_sample_size, True)]

        for buffer, sample_size, is_expert in sources:
            if len(buffer) == 0:
                raise RuntimeError(f"Cannot sample: {'expert' if is_expert else 'agent'} buffer is empty")

        drawn = []
        min_probability = math.inf
        for buffer, sample_size, is_expert in sources:
            source_share = sample_size / self.total_sample_size
            samples, probabilities, min_p = self.sample_from_buffer(buffer, sample_size, source_share)
            min_probability = min(min_probability, min_p)
            drawn += [
                (sample_index, sample, probability, is_expert)
                for (sample_index, sample), probability in zip(samples, probabilities)
            ]

        #----------------------------------Importance Weights----------------------------------------------
        # Correct toward uniform sampling over ALL eligible entries (agent + expert):
        #   w_i = (N * P(i)) ** -beta, normalized by the largest possible w over both buffers.
        eligible_size = sum(len(buffer) for buffer, _, _ in sources)
        max_weight = (eligible_size * min_probability) ** (-self.priority_beta)

        return [
            (sample_index, sample,
             float((eligible_size * probability) ** (-self.priority_beta) / max_weight),
             is_expert)
            for sample_index, sample, probability, is_expert in drawn
        ]


    def epsilon_greedy(self, outputs, epsilon=0.1):

        draw = random.random()

        if draw < 1 - epsilon:  # greedy action
            _, max_action = torch.max(outputs, dim=1)
            action = max_action.item()
        else:  # random action
            action = random.randrange(outputs.shape[1])

        return action

    #----------------------------------Beta / Epsilon Scheduling----------------------------------------------
    def update_epsilon(self):
        progress = min(1.0, self.env_steps / self.epsilon_decay_steps)
        self.epsilon = self.epsilon_start + progress * (self.epsilon_min - self.epsilon_start)

    def update_beta(self):
        # linear 0.6 -> 1.0 over the online budget (env steps); pretraining keeps beta_start
        progress = min(1.0, self.env_steps / self.train_budget)
        self.priority_beta = self.priority_beta_start + progress * (self.priority_beta_end - self.priority_beta_start)


    def load_dataset(self):

        dataset_folder = self.data_path.resolve()

        data = minerl.data.make(
            environment=self.enviorment_name,
            data_dir=str(dataset_folder.parent),
        )

        return data

    #----------------------------------Expert Trajectory Loading----------------------------------------------
    def read_expert_trajectory(self, data, trajectory_name):
        """
        Read one recording in its original order.
        Returns a list of raw transitions (pov, action_id, reward, next_pov, done) where
        action_id is None for actions our discrete map does not support. Unsupported
        steps are KEPT so earlier starting points still see their rewards/observations.
        """
        povs, action_ids, rewards, recorded_done = [], [], [], []
        last_next_state = None
        success = False

        for current_state, action, reward, next_state, done, meta in data.load_data(
                trajectory_name, include_metadata=True):
            pov = self.format_pov(current_state)
            raw_action = {name: np.asarray(value) for name, value in action.items()}

            povs.append(pov)
            action_ids.append(self.action_to_id(raw_action))
            rewards.append(float(reward))
            recorded_done.append(bool(done))
            last_next_state = next_state
            success = str(meta.get("success", "")).lower() == "true"

        if not povs:
            return []

        # next_pov[t] is the same video frame as pov[t + 1]; share the array to save memory
        next_povs = povs[1:] + [self.format_pov(last_next_state)]

        # MineRL always marks the last recorded step done=True and duplicates its last frame.
        # It is a real terminal only when the recording reached the task goal (64 logs).
        terminal = recorded_done[-1] and success
        if not terminal:
            # Recording cutoff: the final next frame is a duplicate, not a real observation,
            # so drop that transition and leave the episode non-terminal (windows bootstrap).
            povs, action_ids, rewards, next_povs = povs[:-1], action_ids[:-1], rewards[:-1], next_povs[:-1]

        dones = [False] * len(povs)
        if terminal:
            dones[-1] = True

        return list(zip(povs, action_ids, rewards, next_povs, dones))


    def build_n_step_record(self, window, priority):
        """
        window: consecutive transitions from ONE episode, starting at the record's step.
        Sums up to n_step_window discounted rewards and stops at a true terminal.
        """
        pov, action_id, reward, next_pov, done = window[0]

        n_reward = 0.0
        for j, (_, _, step_reward, step_next_pov, step_done) in enumerate(window[:self.n_step_window]):
            n_reward += (self.gamma ** j) * step_reward
            n_next_pov = step_next_pov
            n_steps = j + 1
            n_done = step_done
            if step_done:
                break

        return ReplayRecord(pov, action_id, reward, next_pov, done,
                            n_reward, n_next_pov, n_steps, n_done, priority)


    def load_expert_buffer(self):
        priority = 1.0
        data = self.load_dataset()

        # shuffle WHICH trajectories are used (seeded); order inside each one is untouched
        trajectory_names = sorted(data.get_trajectory_names())
        random.shuffle(trajectory_names)

        stats = Counter()
        skipped_actions = Counter()

        for trajectory_name in trajectory_names:
            if len(self.expert_buffer) >= self.expert_buffer.maxlen:
                break

            try:
                transitions = self.read_expert_trajectory(data, trajectory_name)
            except Exception as error:  # a corrupt recording should not stop the whole load
                print(f"Skipping trajectory {trajectory_name}: {error!r}")
                stats["failed_trajectories"] += 1
                continue

            stats["trajectories_used"] += 1
            stats["terminal_trajectories"] += int(bool(transitions) and transitions[-1][4])

            # n-step info uses the FULL trajectory; only the starting action must be supported
            for t, transition in enumerate(transitions):
                stats["transitions_seen"] += 1
                action_id = transition[1]

                if action_id is None: # combindation of actions does not exist for current discrete action mapping
                    stats["skipped_start_transitions"] += 1
                    continue

                record = self.build_n_step_record(transitions[t:t + self.n_step_window], priority)
                self.push(record, buffer=2)
                stats["retained_start_transitions"] += 1

                if len(self.expert_buffer) == self.expert_buffer.maxlen:
                    break

        self.expert_stats = dict(stats)
        seen = max(1, stats["retained_start_transitions"] + stats["skipped_start_transitions"])
        self.log("expert_loaded",
                 buffer_size=len(self.expert_buffer),
                 retained_fraction=round(stats["retained_start_transitions"] / seen, 4),
                 **self.expert_stats)

    def pre_process(self, pov):
        x = torch.as_tensor(pov, dtype=torch.float32, device=self.device)
        if x.ndim == 3:
            x = x.unsqueeze(0)  # (H, W, 3) → (1, H, W, 3)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x / 255.0
        return x

    def format_pov(self, observation):
        """Compact replay storage: copied uint8 RGB at MODEL_RESOLUTION."""
        pov = observation["pov"] if isinstance(observation, dict) else observation
        # copy: the env / data loader may reuse or share this memory
        pov = np.array(pov, dtype=np.uint8, copy=True)
        if pov.ndim != 3 or pov.shape[2] != 3:
            raise ValueError(f"Expected an RGB pov of shape (H, W, 3), got {pov.shape}")
        if pov.shape[:2] != MODEL_RESOLUTION:
            pov = cv2.resize(pov, (MODEL_RESOLUTION[1], MODEL_RESOLUTION[0]), interpolation=cv2.INTER_AREA)
        return pov

    def format_state(self, observation):
        """Observation -> normalized (1, 3, 64, 64) tensor, same path as replay data."""
        return self.pre_process(self.format_pov(observation))

    def to_env_action(self, action_id):
        """Discrete action ID -> full MineRL action dict."""
        env_action = self.env.action_space.noop()
        for name, value in self.actions[action_id].items():
            env_action[name] = np.array(value, copy=True) if isinstance(value, np.ndarray) else value
        return env_action

    #----------------------------------Priority Updates----------------------------------------------
    def update_priority(self, is_expert, sample_index, td_error):
        # replace (not accumulate): |one-step TD error| + epsilon (+ bonus for expert data)
        priority = abs(td_error) + self.priority_epsilon

        if is_expert:
            priority += self.expert_priority_bonus
            buffer = self.expert_buffer
        else:
            buffer = self.agent_buffer
            self.agent_max_priority = max(self.agent_max_priority, priority)

        buffer[sample_index] = buffer[sample_index]._replace(priority=priority)


    def optimize_minibatch(self, samples):
        """One optimizer update from a sampled minibatch (shared by pretrain and train)."""
        loss = 0
        loss_stats = {"one_step": 0.0, "n_step": 0.0, "margin": 0.0}

        for sample_index, sample, importance_weight, is_expert in samples:
            pov, action_id, reward, next_pov, done, n_reward, n_next_pov, n_steps, n_done, priority = sample

            #pre procssing step
            pov = self.pre_process(pov)
            next_pov = self.pre_process(next_pov)

            #----------------------------------One-Step Double DQN Loss----------------------------------------------
            # online net picks the next action, target net scores it
            with torch.no_grad():

                o_q_net_out = self.online_q_net(next_pov)

                max_q_value, max_q_action = torch.max(o_q_net_out, dim=1)

                t_q_net_out = self.target_q_net(next_pov)

                q_value = t_q_net_out[0, max_q_action.item()]

            if done:
                y = reward
            else:
                y = reward + (self.gamma * q_value)

            current_q_values = self.online_q_net(pov)
            predicted_q = current_q_values[0, action_id]  # One scalar (shared by every loss below)

            td_error = y - predicted_q

            self.update_priority(is_expert, sample_index, td_error.detach().item())

            #----------------------------------n-Step Loss Calculation----------------------------------------------
            # n_reward already holds the discounted rewards of the original trajectory window
            yn = n_reward

            if not n_done:
                with torch.no_grad():
                    n_next_pov = self.pre_process(n_next_pov)
                    t_q_net_out = self.target_q_net(n_next_pov)

                    max_q_value, _ = torch.max(t_q_net_out, dim=1)

                    yn += (self.gamma ** n_steps) * max_q_value[0]

            ntd_error = yn - predicted_q
            nloss = .5 * (ntd_error ** 2)

            #----------------------------------Expert-Action margin loss----------------------------------------------
            # only for demonstrations: alternative actions get +margin, the expert action gets 0
            if is_expert:
                margins = torch.full_like(current_q_values, self.margin)
                margins[0, action_id] = 0

                margin_loss = torch.max(current_q_values + margins) - predicted_q
            else:
                margin_loss = 0

            #----------------------------------Combined Weighted Loss----------------------------------------------
            one_step_loss = .5 * (td_error ** 2)
            loss += importance_weight * ( one_step_loss + nloss + margin_loss )

            loss_stats["one_step"] += float(one_step_loss)
            loss_stats["n_step"] += float(nloss)
            loss_stats["margin"] += float(margin_loss)

        loss = (1 / len(samples)) * loss

        #----------------------------------L2 Regularization Loss----------------------------------------------
        # added once per update, outside the minibatch average
        l2_loss = 0
        for parameter in self.online_q_net.parameters():
            l2_loss += (parameter ** 2).sum()

        loss += self.l2_weight * l2_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.optimizer_updates += 1

        #----------------------------------Target Network Synchronization----------------------------------------------
        if self.optimizer_updates % self.weight_update_steps == 0:
            self.target_q_net.load_state_dict(self.online_q_net.state_dict())

        loss_stats = {name: value / len(samples) for name, value in loss_stats.items()}
        loss_stats["total"] = float(loss)
        loss_stats["l2"] = float(l2_loss)
        return loss_stats


    def pretrain(self):

        """
        ------------------- Start Expert Pre-Training -------------------------
        """
        if self.phase != "pretrain":
            print(f"Pretraining already complete (phase={self.phase}); skipping.")
            return

        # a restored checkpoint already holds the expert buffer with its updated priorities
        if len(self.expert_buffer) == 0:
            self.load_expert_buffer()
        if len(self.expert_buffer) == 0:
            raise RuntimeError("Expert buffer is empty after loading; check the dataset and action map")

        self.priority_beta = self.priority_beta_start   # fixed during pretraining
        self.target_q_net.eval()
        self.online_q_net.train()

        running = Counter()
        for i in range(self.pretrain_updates_done, self.pretrain_budget):

            samples = self.replay_buffer(online=False)
            loss_stats = self.optimize_minibatch(samples)
            self.pretrain_updates_done = i + 1

            running.update(loss_stats)
            if self.pretrain_updates_done % self.pretrain_log_every == 0:
                self.log("pretrain_loss", updates=self.pretrain_updates_done,
                         **{k: round(v / self.pretrain_log_every, 5) for k, v in running.items()})
                running = Counter()

            if (self.pretrain_updates_done % self.pretrain_checkpoint_every == 0
                    and self.pretrain_updates_done < self.pretrain_budget):
                self.save_checkpoint("pretrain")

        self.phase = "online"
        self.save_checkpoint("pretrain_complete")

        """
        ------------------- END  Expert Pre-Training -------------------------
        """

    #----------------------------------Agent n-Step Collection----------------------------------------------
    def finalize_oldest_pending(self):
        record = self.build_n_step_record(list(self.pending_transitions), self.agent_max_priority)
        self.push(record, buffer=1)
        self.pending_transitions.popleft()

    def flush_pending(self):
        # episode ended (terminal / time limit) or collection cut off: shorter windows,
        # bootstrapping unless the window hit a true terminal; never crosses a reset
        while self.pending_transitions:
            self.finalize_oldest_pending()


    def train(self):
        """
        ------------------- Start Online Training -------------------------
        """
        if self.phase != "online":
            print(f"Online training not active (phase={self.phase}); skipping.")
            return
        if len(self.expert_buffer) == 0:
            raise RuntimeError("Online training needs the expert buffer from pretraining")

        # MineRL cannot restore the live world: transitions pending from a checkpointed
        # episode are finalized as cutoff windows and play continues in a fresh episode.
        if self.pending_transitions:
            self.log("resume_flush_pending", count=len(self.pending_transitions))
            self.flush_pending()

        self.target_q_net.eval()
        self.online_q_net.train()

        #----------------------------------Agent Interaction----------------------------------------------
        observation = self.env.reset()
        pov = self.format_pov(observation)
        episode_reward, episode_steps = 0.0, 0
        running, running_updates = Counter(), 0

        while self.env_steps < self.train_budget:
            self.update_epsilon()
            self.update_beta()

            with torch.no_grad():
                q_values = self.online_q_net(self.pre_process(pov))
            action_id = self.epsilon_greedy(q_values, epsilon=self.epsilon)

            next_observation, reward, done, info = self.env.step(self.to_env_action(action_id))
            next_pov = self.format_pov(next_observation)

            # gym TimeLimit marks truncation; that is not a true terminal (keep bootstrapping)
            truncated = bool(info.get("TimeLimit.truncated", False)) if isinstance(info, dict) else False
            terminal = bool(done) and not truncated

            self.env_steps += 1
            episode_reward += float(reward)
            episode_steps += 1

            self.pending_transitions.append((pov, action_id, float(reward), next_pov, terminal))
            if len(self.pending_transitions) == self.n_step_window:
                self.finalize_oldest_pending()

            if done:
                self.flush_pending()
                self.episodes_completed += 1
                self.log("episode", episode=self.episodes_completed, episode_return=episode_reward,
                         length=episode_steps, terminal=terminal, env_steps=self.env_steps,
                         epsilon=round(self.epsilon, 4), beta=round(self.priority_beta, 4),
                         updates=self.optimizer_updates)
                observation = self.env.reset()
                pov = self.format_pov(observation)
                episode_reward, episode_steps = 0.0, 0
            else:
                pov = next_pov

            #----------------------------------Online Update----------------------------------------------
            # warm-up: the first warm_up_transitions env steps only collect experience
            if (self.env_steps > self.warm_up_transitions
                    and self.env_steps % self.train_steps == 0
                    and len(self.agent_buffer) >= self.agent_sample_size):
                # no new entries are added during an update, so sampled indices stay valid
                samples = self.replay_buffer(online=True)
                loss_stats = self.optimize_minibatch(samples)

                running.update(loss_stats)
                running_updates += 1
                if running_updates == self.online_log_every:
                    self.log("online_loss", env_steps=self.env_steps, updates=self.optimizer_updates,
                             **{k: round(v / running_updates, 5) for k, v in running.items()})
                    running, running_updates = Counter(), 0

            if self.env_steps % self.online_checkpoint_every == 0 and self.env_steps < self.train_budget:
                self.save_checkpoint("online")

        # collection cutoff at the end of the budget: finalize the shorter windows (bootstrapped)
        self.flush_pending()
        self.phase = "done"
        self.save_checkpoint("final")

        """
        ------------------- END  Online Training -------------------------
        """


    def all_training(self):
        """Expert pretraining, then online training. Completed phases are skipped on resume."""
        if self.phase == "pretrain":
            self.pretrain()
        else:
            print(f"Resumed in phase '{self.phase}': skipping pretraining.")

        if self.phase == "online":
            self.train()

        if self.phase == "done":
            print(f"Training complete: {self.env_steps:,} env steps, "
                  f"{self.optimizer_updates:,} optimizer updates. Run dir: {self.run_dir}")


    def evaluate(self, episodes=5, epsilon=0.05):
        """Play episodes with the loaded online network and report returns."""
        self.online_q_net.eval()
        episode_returns = []

        for episode in range(episodes):
            observation = self.env.reset()
            done, total_reward, steps = False, 0.0, 0
            while not done:
                with torch.no_grad():
                    q_values = self.online_q_net(self.format_state(observation))
                action_id = self.epsilon_greedy(q_values, epsilon=epsilon)
                observation, reward, done, info = self.env.step(self.to_env_action(action_id))
                total_reward += float(reward)
                steps += 1
            episode_returns.append(total_reward)
            print(f"Eval episode {episode + 1}/{episodes}: return={total_reward:.1f} length={steps}")

        print(f"Eval mean return over {episodes} episodes: {np.mean(episode_returns):.2f}")
        return episode_returns

    #----------------------------------Logging----------------------------------------------
    def log(self, event, **fields):
        print(f"[{event}] " + " ".join(f"{k}={v}" for k, v in fields.items()))
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with open(self.run_dir / "training_log.jsonl", "a") as log_file:
            log_file.write(json.dumps({"event": event, **fields}, default=str) + "\n")

    #----------------------------------Checkpointing----------------------------------------------
    def config(self):
        return {
            "seed": self.seed, "gamma": self.gamma, "learning_rate": self.learning_rate,
            "n_step_window": self.n_step_window, "margin": self.margin, "l2_weight": self.l2_weight,
            "warm_up_transitions": self.warm_up_transitions, "train_steps": self.train_steps,
            "weight_update_steps": self.weight_update_steps, "train_budget": self.train_budget,
            "pretrain_budget": self.pretrain_budget,
            "epsilon_start": self.epsilon_start, "epsilon_min": self.epsilon_min,
            "epsilon_decay_steps": self.epsilon_decay_steps,
            "priority_epsilon": self.priority_epsilon, "priority_alpha": self.priority_alpha,
            "priority_beta_start": self.priority_beta_start, "priority_beta_end": self.priority_beta_end,
            "expert_priority_bonus": self.expert_priority_bonus,
            "agent_sample_size": self.agent_sample_size, "expert_sample_size": self.expert_sample_size,
            "agent_buffer_capacity": self.agent_buffer.maxlen,
            "expert_buffer_capacity": self.expert_buffer.maxlen,
            "model_resolution": MODEL_RESOLUTION,
        }

    def action_map_identity(self):
        return {"name": self.action_map_name, "keys": [action_key(a) for a in self.actions]}

    @staticmethod
    def _write_durable(path, write_fn):
        with open(path, "wb") as file:
            write_fn(file)
            file.flush()
            os.fsync(file.fileno())

    @staticmethod
    def _atomic_write(path, write_fn):
        tmp_path = path.with_name(path.name + ".tmp")
        Agent_DQN._write_durable(tmp_path, write_fn)
        os.replace(tmp_path, path)

    def save_checkpoint(self, tag):
        """
        Writes <run_dir>/checkpoints/<name>/{state.pt, replay.pkl} into a temp folder and
        renames it into place, so a model and its replay snapshot always come together.
        latest.txt is only updated after the rename.
        """
        name = f"{tag}_upd{self.optimizer_updates:07d}_env{self.env_steps:08d}"
        checkpoint_root = self.run_dir / "checkpoints"
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        tmp_dir = checkpoint_root / f".tmp_{name}"
        final_dir = checkpoint_root / name

        state = {
            "checkpoint_name": name,
            "phase": self.phase,
            "online_q_net": self.online_q_net.state_dict(),
            "target_q_net": self.target_q_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "counters": {
                "pretrain_updates_done": self.pretrain_updates_done,
                "optimizer_updates": self.optimizer_updates,
                "env_steps": self.env_steps,
                "episodes_completed": self.episodes_completed,
            },
            "schedules": {
                "epsilon": self.epsilon,
                "priority_beta": self.priority_beta,
                "agent_max_priority": self.agent_max_priority,
            },
            "config": self.config(),
            "action_map": self.action_map_identity(),
            "expert_stats": self.expert_stats,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        # plain tuples pickle independently of the module name; shared frame arrays are
        # written once thanks to pickle's object memo
        replay = {
            "checkpoint_name": name,
            "expert_buffer": [tuple(record) for record in self.expert_buffer],
            "agent_buffer": [tuple(record) for record in self.agent_buffer],
            "pending_transitions": list(self.pending_transitions),
        }

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir()
        self._write_durable(tmp_dir / "state.pt", lambda f: torch.save(state, f))
        self._write_durable(tmp_dir / "replay.pkl",
                            lambda f: pickle.dump(replay, f, protocol=pickle.HIGHEST_PROTOCOL))
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(tmp_dir, final_dir)
        self._atomic_write(checkpoint_root / "latest.txt", lambda f: f.write(name.encode()))

        # small weights-only files for evaluation (all kept)
        weights_dir = self.run_dir / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        weights = self.online_q_net.state_dict()
        self._atomic_write(weights_dir / f"{name}.pt", lambda f: torch.save(weights, f))
        self._atomic_write(weights_dir / "latest.pt", lambda f: torch.save(weights, f))

        self._prune_checkpoints(checkpoint_root, keep=name)
        self.log("checkpoint", name=name, phase=self.phase)

    def _prune_checkpoints(self, checkpoint_root, keep):
        checkpoints = sorted(
            (d for d in checkpoint_root.iterdir() if d.is_dir() and not d.name.startswith(".")),
            key=lambda d: (d / "state.pt").stat().st_mtime,
        )
        for old in checkpoints[:-self.keep_last_checkpoints]:
            if old.name != keep:
                shutil.rmtree(old)

    @staticmethod
    def resolve_checkpoint_dir(path):
        """Accepts a run dir, its checkpoints/ dir, or one checkpoint dir."""
        path = Path(path)
        for root in (path / "checkpoints", path):
            if (root / "latest.txt").exists():
                return root / (root / "latest.txt").read_text().strip()
        if (path / "state.pt").exists():
            return path
        raise FileNotFoundError(f"No checkpoint found at {path}")

    def load_checkpoint(self, path):
        checkpoint_dir = self.resolve_checkpoint_dir(path)
        state = torch.load(checkpoint_dir / "state.pt", map_location="cpu", weights_only=False)
        with open(checkpoint_dir / "replay.pkl", "rb") as replay_file:
            replay = pickle.load(replay_file)

        if replay["checkpoint_name"] != state["checkpoint_name"]:
            raise RuntimeError("Replay snapshot does not belong to this model checkpoint")
        if state["action_map"] != self.action_map_identity():
            raise RuntimeError(f"Checkpoint action map {state['action_map']['name']} differs from the current one")
        for key, value in state["config"].items():
            current = self.config().get(key)
            if json.dumps(current, default=str) != json.dumps(value, default=str):
                print(f"WARNING: config '{key}' changed: checkpoint={value} current={current}")

        # networks and optimizer (the restored target net is NOT re-copied from the online net)
        self.online_q_net.load_state_dict(state["online_q_net"])
        self.target_q_net.load_state_dict(state["target_q_net"])
        self.optimizer.load_state_dict(state["optimizer"])

        self.phase = state["phase"]
        counters = state["counters"]
        self.pretrain_updates_done = counters["pretrain_updates_done"]
        self.optimizer_updates = counters["optimizer_updates"]
        self.env_steps = counters["env_steps"]
        self.episodes_completed = counters["episodes_completed"]

        schedules = state["schedules"]
        self.epsilon = schedules["epsilon"]
        self.priority_beta = schedules["priority_beta"]
        self.agent_max_priority = schedules["agent_max_priority"]
        self.expert_stats = state["expert_stats"]

        self.expert_buffer = deque((ReplayRecord(*r) for r in replay["expert_buffer"]),
                                   maxlen=self.expert_buffer.maxlen)
        self.agent_buffer = deque((ReplayRecord(*r) for r in replay["agent_buffer"]),
                                  maxlen=self.agent_buffer.maxlen)
        self.pending_transitions = deque(replay["pending_transitions"])

        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available() and len(rng["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(rng["cuda"])

        # keep writing new checkpoints into the same run
        self.run_dir = checkpoint_dir.parent.parent
        self.log("resumed", checkpoint=state["checkpoint_name"], phase=self.phase,
                 env_steps=self.env_steps, updates=self.optimizer_updates,
                 expert=len(self.expert_buffer), agent=len(self.agent_buffer),
                 pending=len(self.pending_transitions))

    def load_weights(self, weights_path):
        """Load online-network weights for evaluation (weights .pt file or a checkpoint/run dir)."""
        weights_path = Path(weights_path)
        if weights_path.is_dir():
            state = torch.load(self.resolve_checkpoint_dir(weights_path) / "state.pt",
                               map_location=self.device, weights_only=False)
            state_dict = state["online_q_net"]
        else:
            state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)

        self.online_q_net.load_state_dict(state_dict)
        self.target_q_net.load_state_dict(state_dict)
        self.online_q_net.eval()
        print(f"Loaded weights from {weights_path}")
