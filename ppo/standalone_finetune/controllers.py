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

        table_retrieved = self.retrieve_crafting_table()

        if not table_retrieved:
            print(
                "  Warning: crafting table was not confirmed in inventory. "
                "Continuing because the wooden pickaxe is usable."
            )

        if self.done:
            return False

        print(
            "  Wooden pickaxe controller succeeded. "
            f"Inventory: {self.inventory()}"
        )
        return True

    # def retrieve_crafting_table(self, max_steps=100):
    #     """Break the placed crafting table and verify it returns to inventory."""
    #     print("  Retrieving crafting table")

    #     for step_index in range(max_steps):
    #         if self.done:
    #             return False

    #         # Hold attack continuously so block-breaking progress is not reset.
    #         self.step("attack")

    #     # Allow the dropped table to be collected and inventory to update.
    #     for _ in range(10):
    #         if self.done:
    #             return False
    #         self.step("")

    #     table_count = self.inventory().get("crafting_table", 0)

    #     print(
    #         f"  Crafting-table retrieval finished: "
    #         f"crafting_table={table_count}"
    #     )

    #     return table_count >= 1

    def retrieve_crafting_table(
        self,
        attack_steps=100,
        max_recovery_attempts=2,
    ):
        print("  Retrieving crafting table")

        recovery_actions = ["left", "right"]

        for attempt in range(max_recovery_attempts + 1):
            print(
                f"  Table retrieval attempt "
                f"{attempt + 1}/{max_recovery_attempts + 1}"
            )

            for step_index in range(attack_steps):
                if self.done:
                    return False

                self.step("attack")

                if self.has_item("crafting_table"):
                    print(
                        f"  Crafting table retrieved after "
                        f"{step_index + 1} attack steps"
                    )
                    return True

            self.wait(10)

            if self.has_item("crafting_table"):
                return True

            if attempt < max_recovery_attempts:
                action = recovery_actions[attempt]
                print(
                    f"  Table not recovered; repositioning with "
                    f"{action}"
                )
                self.run_action_repeated(action, 2)
                self.wait(5)

        print(
            "  Failed to retrieve crafting table after recovery attempts. "
            f"Inventory: {self.inventory()}"
        )
        return False

    def mine_stone(self, max_steps=900, target_cobblestone=12):
        """Mine downward while recording why the phase stops."""
        print("  Starting stone-mining phase")
        recovery_attempts = 0
        max_recovery_attempts = 3
        no_progress_limit = 75

        last_cobblestone = self.inventory().get("cobblestone", 0)
        best_cobblestone = last_cobblestone
        steps_without_progress = 0
        collection_interval = 25
        no_progress_limit = 150
        stop_reason = "maximum mining steps reached"

        for step_index in range(max_steps):
            if self.done:
                stop_reason = "environment ended"
                break

            self.step("attack")

            if self.done:
                stop_reason = "environment ended"
                break

            steps_without_progress += 1
            current_cobblestone = self.inventory().get("cobblestone", 0)

            if current_cobblestone > best_cobblestone:
                print(
                    f"  Cobblestone progress: "
                    f"{best_cobblestone} -> {current_cobblestone} "
                    f"at mining step {step_index + 1}"
                )
                best_cobblestone = current_cobblestone
                last_cobblestone = current_cobblestone
                steps_without_progress = 0
                recovery_attempts = 0

            if current_cobblestone >= target_cobblestone:
                stop_reason = "cobblestone target reached"
                break

            if (step_index + 1) % collection_interval == 0:
                before_collection = current_cobblestone
                print(
                    f"  Collection pass at mining step {step_index + 1}; "
                    f"cobblestone before={before_collection}"
                )

                # for _ in range(8):
                #     if self.done:
                #         break
                #     self.step("forward")

                for _ in range(8):
                    if self.done:
                        break
                    self.step("")

                current_cobblestone = self.inventory().get("cobblestone", 0)

                print(
                    f"  Collection pass complete; "
                    f"cobblestone after={current_cobblestone}"
                )

                if current_cobblestone > best_cobblestone:
                    best_cobblestone = current_cobblestone
                    last_cobblestone = current_cobblestone
                    steps_without_progress = 0

            if steps_without_progress >= no_progress_limit:
                if recovery_attempts >= max_recovery_attempts:
                    print(
                        "  Stone-mining stopped after "
                        f"{max_recovery_attempts} recovery attempts."
                    )
                    break

                recovery_actions = [
                    ("left", 2),
                    ("right", 4),
                    ("left", 4),
                ]
                action, distance = recovery_actions[recovery_attempts]

                print(
                    f"  Table not recovered; repositioning with "
                    f"{action} for {distance} steps"
                )

                self.run_action_repeated(action, distance)
                self.wait(10)

                recovery_attempts += 1
                steps_without_progress = 0

        final_cobblestone = self.inventory().get("cobblestone", 0)

        print(f"  Stone-mining stop reason: {stop_reason}")
        print(f"  Final cobblestone: {final_cobblestone}")
        print("  Stone-mining phase ended with inventory:", self.inventory())

        return final_cobblestone >= target_cobblestone
