"""
Reinforcement Learning agent that trains on MineRLTreechop environment. It is then evaluated on MineRLObtainDiamond by
running it for a certain number of ticks and then switching to the scripted part that crafts a wooden_pickaxe and digs
down to get some cobblestone.
With default parameters it trains in about 8 hours on a machine with a GeForce RTX 2080 Ti GPU.
It uses less than 8GB RAM and achieves an average reward of 8.3.
"""

import time
import gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.utils.tensorboard import SummaryWriter
import minerl  # it's important to import minerl after SB3, otherwise model.save doesn't work...

# If you want to try out wandb integration, scroll to the bottom an uncomment line regarding `track_exp`
try:
    wandb = None
    import wandb
except ImportError:
    pass

# Parameters:
config = {
    "TRAIN_TIMESTEPS": 2000000,  # number of steps to train the agent for. At 70 FPS 2m steps take about 8 hours.
    "TRAIN_ENV": 'MineRLTreechop-v0',  # training environment for the RL agent. Could use MineRLObtainDiamondDense-v0 here.
    "TRAIN_MODEL_NAME": 'potato',  # name to use when saving the trained agent.
    "TEST_MODEL_NAME": 'potato',  # name to use when loading the trained agent.
    "TEST_EPISODES": 20,  # number of episodes to test the agent for.
    "MAX_TEST_EPISODE_LEN": 18000,  # 18k is the default for MineRLObtainDiamond.
    "TREECHOP_STEPS": 4000,  # number of steps to run RL lumberjack for in evaluations.
    "RECORD_TRAINING_VIDEOS": False,  # if True, records videos of all episodes done during training.
    "RECORD_TEST_VIDEOS": False,  # if True, records videos of all episodes done during evaluation.
    "MIN_LOGS_FOR_HANDOFF": 3,
    "ADAPTIVE_HANDOFF": True,
}
experiment_name = f"ppo_{int(time.time())}"


def make_env(idx):
    def thunk():
        env = gym.make(config["TRAIN_ENV"])
        if idx == 0 and config["RECORD_TRAINING_VIDEOS"]:
            env = gym.wrappers.Monitor(env, f"train_videos/{experiment_name}")
        env = PovOnlyObservation(env)
        env = ActionShaping(env, always_attack=True)
        env = gym.wrappers.RecordEpisodeStatistics(env)  # record stats such as returns
        return env
    return thunk


def track_exp(project_name=None):
    wandb.init(
        anonymous="allow",
        project=project_name,
        config=config,
        sync_tensorboard=True,
        name=experiment_name,
        monitor_gym=True,
        save_code=True,
    )


class PovOnlyObservation(gym.ObservationWrapper):
    """
    Turns the observation space into POV only, ignoring the inventory. This is needed for stable_baselines3 RL agents,
    as they don't yet support dict observations. The support should be coming soon (as of April 2021).
    See following PR for details:
    https://github.com/DLR-RM/stable-baselines3/pull/243
    """
    def __init__(self, env):
        self.last_raw_observation = None
        super().__init__(env)
        self.observation_space = self.env.observation_space['pov']

    def observation(self, observation):
        #PPO stillr eceives only the POV image.
        self.last_raw_observation = observation
        return observation['pov']


class ActionShaping(gym.ActionWrapper):
    """
    The default MineRL action space is the following dict:

    Dict(attack:Discrete(2),
         back:Discrete(2),
         camera:Box(low=-180.0, high=180.0, shape=(2,)),
         craft:Enum(crafting_table,none,planks,stick,torch),
         equip:Enum(air,iron_axe,iron_pickaxe,none,stone_axe,stone_pickaxe,wooden_axe,wooden_pickaxe),
         forward:Discrete(2),
         jump:Discrete(2),
         left:Discrete(2),
         nearbyCraft:Enum(furnace,iron_axe,iron_pickaxe,none,stone_axe,stone_pickaxe,wooden_axe,wooden_pickaxe),
         nearbySmelt:Enum(coal,iron_ingot,none),
         place:Enum(cobblestone,crafting_table,dirt,furnace,none,stone,torch),
         right:Discrete(2),
         sneak:Discrete(2),
         sprint:Discrete(2))

    It can be viewed as:
         - buttons, like attack, back, forward, sprint that are either pressed or not.
         - mouse, i.e. the continuous camera action in degrees. The two values are pitch (up/down), where up is
           negative, down is positive, and yaw (left/right), where left is negative, right is positive.
         - craft/equip/place actions for items specified above.
    So an example action could be sprint + forward + jump + attack + turn camera, all in one action.

    This wrapper makes the action space much smaller by selecting a few common actions and making the camera actions
    discrete. You can change these actions by changing self._actions below. That should just work with the RL agent,
    but would require some further tinkering below with the BC one.
    """
    def __init__(self, env, camera_angle=10, always_attack=False):
        super().__init__(env)

        self.camera_angle = camera_angle
        self.always_attack = always_attack
        self._actions = [
            [('attack', 1)],
            [('forward', 1)],
            # [('back', 1)],
            # [('left', 1)],
            # [('right', 1)],
            # [('jump', 1)],
            # [('forward', 1), ('attack', 1)],
            # [('craft', 'planks')],
            [('forward', 1), ('jump', 1)],
            [('camera', [-self.camera_angle, 0])],
            [('camera', [self.camera_angle, 0])],
            [('camera', [0, self.camera_angle])],
            [('camera', [0, -self.camera_angle])],
        ]

        self.actions = []
        for actions in self._actions:
            act = self.env.action_space.noop()
            for a, v in actions:
                act[a] = v
            if self.always_attack:
                act['attack'] = 1
            self.actions.append(act)

        self.action_space = gym.spaces.Discrete(len(self.actions))

    def action(self, action):
        return self.actions[action]


def train():
    env = DummyVecEnv([make_env(i) for i in range(1)])
    # For all the PPO hyperparameters you could tune see this:
    # https://github.com/DLR-RM/stable-baselines3/blob/6f822b9ed7d6e8f57e5a58059923a5b24e8db283/stable_baselines3/ppo/ppo.py#L16
    model = PPO('CnnPolicy', env, verbose=1, tensorboard_log=f"runs/{experiment_name}")
    model.learn(total_timesteps=config["TRAIN_TIMESTEPS"])  # 2m steps is about 8h at 70 FPS
    model.save(config["TRAIN_MODEL_NAME"])

    # MineRL might throw an exception when closing on Windows, but it can be ignored (the environment does close).
    try:
        env.close()
    except Exception:
        pass


def str_to_act(env, actions):
    """
    Simplifies specifying actions for the scripted part of the agent.
    Some examples for a string with a single action:
        'craft:planks'
        'camera:[10,0]'
        'attack'
        'jump'
        ''
    There should be no spaces in single actions, as we use spaces to separate actions with multiple "buttons" pressed:
        'attack sprint forward'
        'forward camera:[0,10]'

    :param env: base MineRL environment.
    :param actions: string of actions.
    :return: dict action, compatible with the base MineRL environment.
    """
    act = env.action_space.noop()
    for action in actions.split():
        if ":" in action:
            k, v = action.split(':')
            if k == 'camera':
                act[k] = eval(v)
            else:
                act[k] = v
        else:
            act[action] = 1
    return act


def inventory_snapshot(last_raw_observation):
    #Return only nonzero inventory items as regular Python integers.
    if last_raw_observation is None:
        return {}
    
    inventory = last_raw_observation.get("inventory", {})

    return {
        item: int(count)
        for item, count in inventory.items()
        if int(count) > 0
    }

def equipped_item_snapshot(raw_observation):
    if raw_observation is None:
        return "unknown"

    equipped_items = raw_observation.get("equipped_items", {})
    mainhand = equipped_items.get("mainhand", {})

    return mainhand.get("type", "unknown")


class ScriptController:
    """Inventory-aware controller for the scripted part of an episode."""

    def __init__(self, env, raw_obs_wrapper):
        self.env = env
        self.raw_obs_wrapper = raw_obs_wrapper
        self.script_reward = 0.0
        self.steps = 0
        self.done = False

    def inventory(self):
        return inventory_snapshot(
            self.raw_obs_wrapper.last_raw_observation
        )

    def has_item(self, item, minimum_count=1):
        return self.inventory().get(item, 0) >= minimum_count

    def step(self, action):
        """Send one base-environment action and update controller bookkeeping."""
        if self.done:
            return

        _, reward, self.done, _ = self.env.step(
            str_to_act(self.env, action)
        )
        self.script_reward += float(reward)
        self.steps += 1

    def wait(self, steps):
        for _ in range(steps):
            self.step("")
            if self.done:
                break

    def wait_for_item(self, item, minimum_count=1, timeout=100):
        """Wait until an inventory item appears or the timeout is reached."""
        for wait_step in range(1, timeout + 1):
            self.step("")

            if self.has_item(item, minimum_count):
                print(
                    f"  Detected {item}={self.inventory().get(item, 0)} "
                    f"after {wait_step} wait steps"
                )
                return True

            if self.done:
                break

        print(
            f"  Failed to detect {item} within {timeout} wait steps. "
            f"Inventory: {self.inventory()}"
        )
        return False

    def wait_for_equipped_item(self, item, timeout=50):
        for _ in range(timeout):
            self.step("")

            equipped = equipped_item_snapshot(
                self.raw_obs_wrapper.last_raw_observation
            )

            if equipped == item:
                print(f"  Equipped item confirmed: {item}")
                return True

            if self.done:
                break

        print(
            f"  Failed to equip {item}. "
            f"Current item: "
            f"{equipped_item_snapshot(self.raw_obs_wrapper.last_raw_observation)}"
        )
        return False

    def run_action_repeated(self, action, repetitions, wait_between=0):
        for _ in range(repetitions):
            self.step(action)
            if self.done:
                return
            if wait_between:
                self.wait(wait_between)

    def place_crafting_table(self, attempts=3):
        """Try placing the table several times before nearby crafting."""
        for attempt in range(1, attempts + 1):
            print(f"  Crafting-table placement attempt {attempt}/{attempts}")
            self.step("place:crafting_table")
            self.wait(10)
            if self.done:
                return False

        return True

    def craft_wooden_pickaxe(self):
        """Craft and equip a wooden pickaxe, returning whether it succeeded."""
        print("  Starting wooden-pickaxe controller")

        # Give the handoff state time to settle before crafting.
        self.wait(20)

        # Craft planks and sticks with small synchronization gaps.
        self.run_action_repeated("craft:planks", 4, wait_between=3)
        self.run_action_repeated("craft:stick", 2, wait_between=3)

        # Send the crafting-table action once, then wait for inventory confirmation.
        self.step("craft:crafting_table")
        if not self.wait_for_item("crafting_table", timeout=100):
            return False

        # Reproduce the baseline's approach/orientation before placing.
        self.run_action_repeated("camera:[10,0]", 18)
        self.run_action_repeated("attack", 20)
        self.wait(10)
        self.step("jump")
        self.wait(5)

        if not self.place_crafting_table():
            return False

        # Look slightly up before nearby crafting, as in the original baseline.
        self.step("camera:[-1,0]")
        self.step("nearbyCraft:wooden_pickaxe")
        self.step("camera:[1,0]")

        if not self.wait_for_item("wooden_pickaxe", timeout=50):
            return False

        self.step("equip:wooden_pickaxe")

        if not self.wait_for_equipped_item(
            "wooden_pickaxe",
            timeout=50,
        ):
            return False

        print(
            "  Wooden pickaxe controller succeeded. "
            f"Inventory: {self.inventory()}"
        )
        return True

    def mine_stone(self, max_steps=600, target_cobblestone=12):
        """Mine downward until enough cobblestone is collected or timeout."""
        print("  Starting stone-mining phase")

        for _ in range(max_steps):
            self.step("attack")

            if self.has_item("cobblestone", target_cobblestone):
                print(
                    f"  Reached cobblestone target: "
                    f"{self.inventory().get('cobblestone', 0)}"
                )
                return True

            if self.done:
                break

        print(
            "  Stone-mining phase ended with inventory:",
            self.inventory()
        )
        return self.has_item("cobblestone", target_cobblestone)

def test():
    writer = SummaryWriter(f"runs/{experiment_name}")
    env = gym.make('MineRLObtainDiamond-v0').env
    # Leave enough time for the controller to wait for inventory updates,
    # retry placement, and mine stone after the PPO handoff.
    controller_budget = 1200
    time_limit = min(
        config["MAX_TEST_EPISODE_LEN"],
        config["TREECHOP_STEPS"] + controller_budget,
    )
    env = gym.wrappers.TimeLimit(env, time_limit)

    # optional interactive mode, where you can connect to your agent and play together (see link for details):
    # https://minerl.io/docs/tutorials/minerl_tools.html#interactive-mode-minerl-interactor
    # env.make_interactive(port=6666, realtime=True)

    if config["RECORD_TEST_VIDEOS"]:
        env = gym.wrappers.Monitor(env, f"test_videos/{experiment_name}")
    env = PovOnlyObservation(env)
    env = ActionShaping(env, always_attack=True)
    env1 = env.env
    raw_obs_wrapper = env1

    model = PPO.load(config["TEST_MODEL_NAME"], verbose=1, device="cpu")
    model.set_env(env)

    for episode in range(config["TEST_EPISODES"]):
        episode_start_time = time.perf_counter()
        obs = env.reset()
        done = False
        total_reward = 0
        steps = 0
        rl_reward = 0.0
        script_reward = 0.0
        handoff_inventory = {}

        # RL part to get some logs:
        ppo_start_time = time.perf_counter()
        max_treechop_steps = config["TREECHOP_STEPS"]
        handoff_reason = "maximum PPO steps reached"
        log_ready_steps = 0

        for i in range(max_treechop_steps):
            action = model.predict(obs.copy())
            obs, reward, done, _ = env.step(action[0])

            total_reward += reward
            rl_reward += reward
            steps += 1

            inventory = inventory_snapshot(
                raw_obs_wrapper.last_raw_observation
            )

            if inventory.get("log", 0) >= config["MIN_LOGS_FOR_HANDOFF"]:
                log_ready_steps += 1
                
            else:
                log_ready_steps = 0

            if log_ready_steps >= 5:
                handoff_reason = "minimum log requirement reached"
                break

            if done:
                handoff_reason = "environment ended"
                break

        if not done:
            for _ in range(20):
                obs, reward, done, _ = env1.step(
                    str_to_act(env1, "")
                )
                total_reward += reward
                rl_reward += reward
                steps += 1

                if done:
                    break

        handoff_inventory = inventory_snapshot(
            raw_obs_wrapper.last_raw_observation
        )

        print(
            f"Episode #{episode + 1} RL-to-script handoff "
            f"at step {steps}: {handoff_reason}"
        )
        print(f"  RL reward: {rl_reward}")
        print(f"  Inventory: {handoff_inventory}")

        ppo_elapsed = time.perf_counter() - ppo_start_time

        # Inventory-aware scripted controller.
        pickaxe_success = False
        controller_elapsed = 0.0
        controller_inventory = handoff_inventory

        has_enough_logs = (
            handoff_inventory.get(
                "log",
                0
            ) >= config["MIN_LOGS_FOR_HANDOFF"]
        )

        if not done and has_enough_logs:
            controller_start_time = time.perf_counter()

            controller = ScriptController(
                env1,
                raw_obs_wrapper
            )

            pickaxe_success = controller.craft_wooden_pickaxe()

            if pickaxe_success and not controller.done:
                controller.mine_stone()

            script_reward = controller.script_reward
            total_reward += script_reward
            steps += controller.steps
            done = controller.done
            controller_inventory = controller.inventory()
            controller_elapsed = (
                time.perf_counter() - controller_start_time
            )
        else:
            print(
                "  Skipping controller: insufficient logs "
                "or environment already ended."
            )

        print(
            "  Controller result:",
            f"wooden_pickaxe={pickaxe_success}, "
            f"inventory={controller_inventory}",
        )

        episode_elapsed = time.perf_counter() - episode_start_time
        print(f"  PPO/settling wall time: {ppo_elapsed:.2f} seconds")
        print(
            f"  Controller wall time: "
            f"{controller_elapsed:.2f} seconds"
        )
        print(f"  Total wall time: {episode_elapsed:.2f} seconds")
        if episode_elapsed > 0:
            print(
                f"  Wall-clock steps/sec: "
                f"{steps / episode_elapsed:.2f}"
            )

        print(
            "Raw observation keys:",
            list(raw_obs_wrapper.last_raw_observation.keys())
        )

        final_inventory = inventory_snapshot(
            raw_obs_wrapper.last_raw_observation
        )

        print(
            f"Episode #{episode + 1} summary:\n"
            f"  RL reward: {rl_reward}\n"
            f"  Script reward: {script_reward}\n"
            f"  Total reward: {total_reward}\n"
            f"  Episode length: {steps}\n"
            f"  Wall time: {episode_elapsed:.2f} seconds\n"
            f"  Final inventory: {final_inventory}"
        )

        writer.add_scalar("return", total_reward, global_step=episode)

    env.close()


def main():
    # uncomment the following to upload the logs and videos to Weights and Biases
    # track_exp(project_name="minerl")

    # train()
    test()


if __name__ == '__main__':
    main()
