from env_components import (
    str_to_act,
    inventory_snapshot,
    equipped_item_snapshot,
)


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
