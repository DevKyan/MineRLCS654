"""
Quick checks for the DQfD agent that do not need Minecraft.

    python Tree_Chop/validate_agent.py                  # synthetic checks only
    python Tree_Chop/validate_agent.py --real-data 3    # + load 3 real expert trajectories,
                                                        #   report action coverage, 20 pretrain updates
"""
import argparse
import math
import random
import sys
import tempfile
from collections import deque, OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from DQfD_agent import Agent_DQN, ReplayRecord, ACTION_MAP_NAME  # noqa: E402
from action_maps import ACTION_MAPS  # noqa: E402

ACTIONS, ACTION_TO_ID = ACTION_MAPS[ACTION_MAP_NAME]


#----------------------------------Fakes----------------------------------------------
class FakeActionSpace:
    def noop(self):
        return OrderedDict(attack=0, back=0, camera=np.zeros(2, dtype=np.float32), forward=0,
                           jump=0, left=0, right=0, sneak=0, sprint=0)


class FakeEnv:
    """Episodes alternate: 5-step true terminal, then 4-step time-limit truncation. Reward = step index."""
    def __init__(self):
        self.action_space = FakeActionSpace()
        self.episode = -1
        self.t = 0
        self.frame = np.zeros((64, 64, 3), dtype=np.uint8)   # reused buffer, like a real env might

    def _obs(self):
        self.frame[...] = (self.t * 10) % 256   # overwrite in place to catch missing copies
        return {"pov": self.frame}

    def reset(self):
        self.episode += 1
        self.t = 0
        return self._obs()

    def step(self, action):
        assert set(action) == set(self.action_space.noop()), "incomplete action dict"
        self.t += 1
        length, truncate = (5, False) if self.episode % 2 == 0 else (4, True)
        done = self.t >= length
        info = {"TimeLimit.truncated": True} if (done and truncate) else {}
        return self._obs(), float(self.t), done, info


class FakeData:
    """Mimics MineRL 0.4.4 DataPipeline.get_trajectory_names / load_data(include_metadata=True)."""
    def __init__(self, trajectories):
        self.trajectories = trajectories   # name -> (actions, rewards, success)

    def get_trajectory_names(self):
        return list(self.trajectories)

    def load_data(self, name, include_metadata=False):
        actions, rewards, success = self.trajectories[name]
        frames = [np.full((64, 64, 3), i, dtype=np.uint8) for i in range(len(rewards) + 1)]
        frames[-1] = frames[-2]                       # MineRL duplicates the last frame
        for i, (action, reward) in enumerate(zip(actions, rewards)):
            done = i == len(rewards) - 1              # MineRL always marks the last step done
            yield ({"pov": frames[i]}, action, np.float32(reward), {"pov": frames[i + 1]},
                   np.bool_(done), {"success": "True" if success else "False"})


def make_agent(run_dir):
    args = SimpleNamespace(run_dir=str(run_dir), seed=0, run_name="validate")
    agent = Agent_DQN(FakeEnv(), args)
    agent.device = torch.device("cpu")
    agent.online_q_net.to("cpu"); agent.target_q_net.to("cpu")
    return agent


def supported(action_id):
    return {k: (np.array(v) if isinstance(v, np.ndarray) else np.int64(v)) for k, v in ACTIONS[action_id].items()}


def unsupported():
    action = supported(0)
    action["back"] = np.int64(1)     # back + sprint, no camera: dropped by every action map
    action["sprint"] = np.int64(1)
    return action


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"  ok  {message}")


#----------------------------------Checks----------------------------------------------
def check_action_map(agent):
    print(f"Action map {ACTION_MAP_NAME}")
    check(agent.num_actions == len(ACTIONS) and agent.online_q_net.advantage_head.out_features == len(ACTIONS),
          f"DQN outputs {len(ACTIONS)} Q-values")
    check(all(ACTION_TO_ID(supported(i)) == i for i in range(len(ACTIONS))), "every action maps back to its own ID")
    check(ACTION_TO_ID(unsupported()) is None, "back + sprint is unsupported")
    for action_id in range(len(ACTIONS)):
        env_action = agent.to_env_action(action_id)
        assert set(env_action) == set(FakeActionSpace().noop())
    check(True, "every ID converts to a complete env action")


def check_expert_loading(agent):
    print("Expert loading / n-step continuity")
    g = agent.gamma
    data = FakeData({
        # step 1 unsupported: step 0's 3-step return must still include its reward
        "terminal_traj": ([supported(1), unsupported(), supported(3), supported(5)], [1, 2, 4, 8], True),
        # recording cutoff: last transition dropped, nothing terminal
        "cutoff_traj": ([supported(1), supported(1), supported(1)], [1, 1, 1], False),
    })
    agent.load_dataset = lambda: data
    agent.load_expert_buffer()

    records = list(agent.expert_buffer)
    first = [r for r in records if math.isclose(r.n_reward, 1 + g * 2 + g ** 2 * 4)]
    check(len(first) == 1 and first[0].n_steps == 3 and not first[0].n_done,
          "step 0 keeps rewards of unsupported step 1 (n_reward = 1 + g*2 + g^2*4)")
    last = [r for r in records if r.done]
    check(len(last) == 1 and last[0].reward == 8 and last[0].n_steps == 1 and last[0].n_done,
          "last step of a successful recording is a true terminal, window length 1")
    third = [r for r in records if math.isclose(r.n_reward, 4 + g * 8)]
    check(len(third) == 1 and third[0].n_steps == 2 and third[0].n_done,
          "window stops at the terminal (n_steps=2, n_done)")
    check(agent.expert_stats["skipped_start_transitions"] == 1, "one unsupported start skipped")
    # cutoff_traj windows sum to <= 2; terminal_traj windows sum to > 5
    # (select by value: `in` on records would compare numpy frames element-wise)
    cutoff = [r for r in records if r.n_reward <= 2]
    check(len(cutoff) == 2 and not any(r.done or r.n_done for r in cutoff),
          "cutoff recording: final transition dropped, nothing marked terminal")
    check(all(r.pov.dtype == np.uint8 and r.pov.shape == (64, 64, 3) for r in records), "uint8 64x64x3 storage")
    check(third[0].next_pov is last[0].pov, "next_pov[t] and pov[t+1] share one array")


def check_online_collection_and_updates(agent):
    print("Online collection / mixed updates")
    agent.phase = "online"
    agent.train_budget = 60
    agent.warm_up_transitions = 30
    agent.train_steps = 4
    agent.online_checkpoint_every = 10 ** 9
    agent.train()

    records = list(agent.agent_buffer)
    g = agent.gamma
    check(agent.env_steps == 60 and len(agent.pending_transitions) == 0, "budget reached, pending flushed")
    ep0 = records[:5]
    check([r.reward for r in ep0] == [1, 2, 3, 4, 5], "terminal episode rewards in order")
    check(math.isclose(ep0[0].n_reward, 1 + 2 * g + 3 * g ** 2) and ep0[0].n_steps == 3, "full 3-step window")
    check(ep0[3].n_steps == 2 and ep0[3].n_done and ep0[4].n_steps == 1 and ep0[4].done,
          "shorter windows at true terminal, no bootstrap")
    ep1 = records[5:9]
    check(not any(r.done or r.n_done for r in ep1) and ep1[-1].n_steps == 1,
          "time-limit truncation is not terminal (bootstraps)")
    check(ep0[0].pov[0, 0, 0] == 0 and ep0[1].pov[0, 0, 0] == 10, "observations copied (env reuses memory)")
    expected_updates = len([s for s in range(31, 61) if s % 4 == 0])
    check(agent.optimizer_updates == expected_updates, f"{expected_updates} online updates after warm-up")
    check(agent.phase == "done", "phase -> done with final checkpoint")


def check_sampling(agent):
    print("Mixed sampling probabilities / importance weights")
    agent.priority_beta = 0.7
    a = agent.priority_alpha
    for i in range(len(agent.agent_buffer)):
        agent.agent_buffer[i] = agent.agent_buffer[i]._replace(priority=1.0 + i)
    for i in range(len(agent.expert_buffer)):
        agent.expert_buffer[i] = agent.expert_buffer[i]._replace(priority=2.0 + i)

    agent_scaled = np.array([r.priority for r in agent.agent_buffer]) ** a
    expert_scaled = np.array([r.priority for r in agent.expert_buffer]) ** a
    p_agent = 24 / 32 * agent_scaled / agent_scaled.sum()
    p_expert = 8 / 32 * expert_scaled / expert_scaled.sum()
    n = len(agent.agent_buffer) + len(agent.expert_buffer)
    max_w = (n * min(p_agent.min(), p_expert.min())) ** -agent.priority_beta

    samples = agent.replay_buffer(online=True)
    check(sum(not s[3] for s in samples) == 24 and sum(s[3] for s in samples) == 8, "24 agent + 8 expert")
    for index, record, weight, is_expert in samples:
        p = (p_expert if is_expert else p_agent)[index]
        source = agent.expert_buffer if is_expert else agent.agent_buffer
        assert source[index] is record
        assert math.isclose(weight, (n * p) ** -agent.priority_beta / max_w, rel_tol=1e-9)
    check(True, "weights = (N_total * P_mixed)^-beta / global max, indices point into the right buffer")
    check(max(s[2] for s in samples) <= 1.0 + 1e-12, "weights <= 1")


def check_priority_and_margin(agent):
    print("Priority updates / source-specific margin loss")
    agent.update_priority(True, 0, 0.5)
    agent.update_priority(True, 0, 0.5)
    check(math.isclose(agent.expert_buffer[0].priority, 0.5 + agent.priority_epsilon + 1.0),
          "expert priority = |td| + eps + bonus (replaced, not accumulated)")
    agent.update_priority(False, 0, -0.25)
    check(math.isclose(agent.agent_buffer[0].priority, 0.25 + agent.priority_epsilon), "agent priority has no bonus")

    agent_only = [(i, agent.agent_buffer[i], 1.0, False) for i in range(4)]
    check(agent.optimize_minibatch(agent_only)["margin"] == 0.0, "no margin loss on agent samples")
    expert_only = [(i, agent.expert_buffer[i], 1.0, True) for i in range(2)]
    check(agent.optimize_minibatch(expert_only)["margin"] >= 0.0, "margin loss computed for expert samples")


def check_checkpoint_roundtrip(agent, run_dir):
    print("Checkpoint save / load")
    agent.phase = "online"
    agent.pending_transitions = deque(list(agent.pending_transitions) + [agent.agent_buffer[0][:5]])
    agent.save_checkpoint("roundtrip")
    after_save = (random.random(), float(np.random.rand()), float(torch.rand(1)))

    restored = make_agent(run_dir)
    restored.load_checkpoint(run_dir)
    after_load = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    check(after_save == after_load, "python / numpy / torch RNG states restored")

    for name in ("online_q_net", "target_q_net"):
        a, b = getattr(agent, name).state_dict(), getattr(restored, name).state_dict()
        assert all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)
    check(True, "online and target networks restored (target not overwritten)")
    check(restored.optimizer.state_dict()["state"].keys() == agent.optimizer.state_dict()["state"].keys(),
          "optimizer state restored")
    check((restored.phase, restored.env_steps, restored.optimizer_updates, restored.pretrain_updates_done,
           restored.epsilon, restored.priority_beta) ==
          (agent.phase, agent.env_steps, agent.optimizer_updates, agent.pretrain_updates_done,
           agent.epsilon, agent.priority_beta), "phase, counters and schedules restored")

    def same(r1, r2):
        return all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y for x, y in zip(r1, r2))
    check(len(restored.expert_buffer) == len(agent.expert_buffer)
          and all(same(x, y) for x, y in zip(agent.expert_buffer, restored.expert_buffer)),
          "expert replay incl. priorities and n-step fields")
    check(len(restored.agent_buffer) == len(agent.agent_buffer)
          and all(same(x, y) for x, y in zip(agent.agent_buffer, restored.agent_buffer)), "agent replay")
    check(len(restored.pending_transitions) == len(agent.pending_transitions), "pending n-step queue")

    restored.load_expert_buffer = lambda: (_ for _ in ()).throw(AssertionError("reloaded demonstrations"))
    restored.pretrain()
    check(restored.phase == "online", "resume in online phase skips pretraining")
    checkpoints = [d for d in (run_dir / "checkpoints").iterdir() if d.is_dir() and not d.name.startswith(".")]
    check(len(checkpoints) <= agent.keep_last_checkpoints, f"only last {agent.keep_last_checkpoints} checkpoints kept")
    check((run_dir / "weights" / "latest.pt").exists(), "weights-only file for evaluation")
    restored.load_weights(run_dir / "weights" / "latest.pt")


def check_real_data(count, run_dir):
    print(f"Real expert data: {count} trajectories")
    agent = make_agent(run_dir)
    data = agent.load_dataset()
    names = sorted(data.get_trajectory_names())
    print(f"  {len(names)} trajectory names found")
    first_obs, first_action, reward, _, done, meta = next(data.load_data(names[0], include_metadata=True))
    print(f"  load_data shapes: pov={np.shape(first_obs['pov'])} {first_obs['pov'].dtype}, "
          f"camera={np.shape(first_action['camera'])}, attack={np.shape(first_action['attack'])}, "
          f"reward={type(reward).__name__}, done={type(done).__name__}, success={meta.get('success')}")

    class Limited:
        def get_trajectory_names(self):
            return names[:count]
        def load_data(self, *a, **k):
            return data.load_data(*a, **k)
    agent.load_dataset = lambda: Limited()
    agent.load_expert_buffer()
    print(f"  coverage: {agent.expert_stats}")

    agent.pretrain_budget = 20
    agent.pretrain_log_every = 10
    agent.pretrain_checkpoint_every = 10
    agent.pretrain()
    check(agent.phase == "online" and agent.optimizer_updates == 20, "20 pretraining updates on real data")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-data", type=int, default=0, help="number of real trajectories to load")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run"
        agent = make_agent(run_dir)
        check_action_map(agent)
        check_expert_loading(agent)
        check_online_collection_and_updates(agent)
        check_sampling(agent)
        check_priority_and_margin(agent)
        check_checkpoint_roundtrip(agent, run_dir)
        if args.real_data:
            check_real_data(args.real_data, Path(tmp) / "real")
    print("All checks passed.")


if __name__ == "__main__":
    main()
