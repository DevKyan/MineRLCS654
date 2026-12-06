"""
Scripted controller for the stages that don't need vision:
craft_wood, get_stone, craft_stone and craft_iron.

Every action that should change the inventory is confirmed by watching the
inventory (act_and_confirm), so a failure is reported at the step where it
happened (for example "place crafting_table") instead of several steps later.

Placing blocks: the usual trick (from the MineRL 2021 baseline) is to look
straight down, jump, and place the block under your feet. That needs about
3 blocks of headroom, so in a 2-block-high tunnel the block is placed on the
floor in front instead (place_in_front).

Wood is crafted just in time (ensure_planks / ensure_sticks), so logs are only
turned into planks when something needs them.
"""

import stages
from env_components import (
    str_to_act,
    inventory_snapshot,
    equipped_item_snapshot,
)

# Best first.
PICKAXES = ("iron_pickaxe", "stone_pickaxe", "wooden_pickaxe")


class ScriptController:
    """
    Runs one scripted stage at a time. run(stage) returns True if it finished.
    """

    def __init__(self, env, raw_obs_wrapper, log=print):
        # Environment that takes MineRL dictionary actions.
        self.env = env

        # Wrapper holding the latest full observation (inventory, equipped item).
        self.raw = raw_obs_wrapper

        self.log = log
        self.steps = 0
        self.done = False
        self.last_failure = None

        # Blocks we placed and are still next to: item -> "below" or "front".
        self.placed_here = {}

    # Reading the observation

    def inventory(self):
        return inventory_snapshot(self.raw.last_raw_observation)

    def count(self, item):
        return self.inventory().get(item, 0)

    def equipped(self):
        return equipped_item_snapshot(self.raw.last_raw_observation)

    def fail(self, what):
        """
        Record why a stage failed, log it, and return False.
        """

        self.last_failure = what
        self.log("  controller failed: {} | inventory {}".format(what, self.inventory()))
        return False

    # Basic moves

    def step(self, action):
        """
        Send one action string (see str_to_act) to the environment.
        """

        if self.done:
            return

        _, _, self.done, _ = self.env.step(str_to_act(self.env, action))
        self.steps += 1

    def wait(self, steps):
        for _ in range(steps):
            if self.done:
                return
            self.step("")

    def repeat(self, action, repetitions):
        for _ in range(repetitions):
            if self.done:
                return
            self.step(action)

    def act_and_confirm(self, action, item, increase=True, timeout=20):
        """
        Send `action` once, then wait up to `timeout` steps for the count of
        `item` to go up (or down, with increase=False).
        """

        before = self.count(item)
        self.step(action)

        for _ in range(timeout + 1):
            now = self.count(item)

            if increase:
                changed = now > before
            else:
                changed = now < before

            if changed:
                return True

            if self.done:
                return False

            self.step("")

        return False

    def look_down(self):
        # Pitch is capped at +90, so this always ends looking straight down.
        self.repeat("camera:[10,0]", 18)

    def look_level(self):
        # Look straight up (capped at -90), then 90 degrees down = level.
        self.repeat("camera:[-10,0]", 18)
        self.repeat("camera:[10,0]", 9)

    def look_front_down(self):
        """
        Camera 60 degrees below level. From eye height (1.62 blocks) this hits
        the block ahead at about knee height or, if that space is open, the
        floor about 0.9 blocks ahead.
        """

        self.look_level()
        self.repeat("camera:[10,0]", 6)

    # Crafting

    def ensure_planks(self, needed):
        while self.count("planks") < needed:
            if self.done:
                return False

            if self.count("log") < 1:
                return self.fail("need {} planks, no logs left".format(needed))

            if not self.act_and_confirm("craft:planks", "planks"):
                return self.fail("craft planks")

        return True

    def ensure_sticks(self, needed):
        while self.count("stick") < needed:
            if self.done:
                return False

            if not self.ensure_planks(2):
                return False

            if not self.act_and_confirm("craft:stick", "stick"):
                return self.fail("craft stick")

        return True

    def ensure_table_item(self):
        if self.count("crafting_table") >= 1:
            return True

        if not self.ensure_planks(4):
            return False

        if not self.act_and_confirm("craft:crafting_table", "crafting_table"):
            return self.fail("craft crafting_table")

        return True

    def nearby(self, verb, item, timeout=30):
        """
        nearbyCraft / nearbySmelt one `item`.

        Crafting while looking exactly straight down at the table doesn't
        work, so the camera is nudged up 1 degree and back.
        """

        self.step("camera:[-1,0]")

        crafted = self.act_and_confirm(
            "{}:{}".format(verb, item),
            item,
            timeout=timeout,
        )

        self.step("camera:[1,0]")
        return crafted

    # Equipping

    def equip(self, item, timeout=50):
        if self.equipped() == item:
            return True

        if self.count(item) < 1:
            return self.fail("no {} to equip".format(item))

        self.step("equip:" + item)

        for _ in range(timeout):
            if self.equipped() == item:
                return True

            if self.done:
                return False

            self.step("")

        return self.fail("equip " + item)

    def equip_best_pickaxe(self):
        for pickaxe in PICKAXES:
            if self.count(pickaxe) >= 1:
                return self.equip(pickaxe)

        return self.fail("no pickaxe")

    # Placing and picking up blocks

    def place_below(self, item, attempts=3, report=True):
        """
        Jump and place `item` under your feet; confirmed by the count dropping.

        With report=False a failure is only logged, so place_here can try
        placing in front instead.
        """

        if self.count(item) < 1:
            return self.fail("no {} to place".format(item))

        self.look_down()

        for _ in range(attempts):
            self.step("jump")

            # Near the top of the jump the space below the feet is free.
            self.wait(5)

            placed = self.act_and_confirm(
                "place:" + item,
                item,
                increase=False,
                timeout=10,
            )

            if placed:
                # Land on it.
                self.wait(10)
                self.placed_here[item] = "below"
                return True

            if self.done:
                return False

            self.wait(10)

        if report:
            return self.fail("place " + item)

        self.log("  could not place {} under the feet (no room to jump?); trying in front".format(item))
        return False

    def place_in_front(self, item, attempts=2, clear_steps=40):
        """
        Place `item` on the floor directly ahead, after mining whatever is
        there at foot level. Needs no headroom.

        Turns 90 degrees for each block already placed in front, so placing
        a table never mines out the furnace.
        """

        if self.count(item) < 1:
            return self.fail("no {} to place".format(item))

        # A pickaxe that just broke leaves the hand empty.
        has_pickaxe = False
        for pickaxe in PICKAXES:
            if self.count(pickaxe):
                has_pickaxe = True

        if has_pickaxe:
            self.equip_best_pickaxe()

        blocks_in_front = 0
        for where in self.placed_here.values():
            if where == "front":
                blocks_in_front += 1

        self.repeat("camera:[0,10]", 9 * blocks_in_front)
        self.look_front_down()

        for _ in range(attempts):
            # Open the space ahead (harmless if it is already open).
            self.repeat("attack", clear_steps)
            self.wait(5)

            placed = self.act_and_confirm(
                "place:" + item,
                item,
                increase=False,
                timeout=10,
            )

            if placed:
                self.placed_here[item] = "front"
                return True

            if self.done:
                return False

        return self.fail("place {} (under the feet and in front)".format(item))

    def place_here(self, item):
        """
        Place `item` next to the agent, unless one is already placed here
        (so a retry after a failed craft reuses it).

        Under the feet if there is room to jump, otherwise on the floor in
        front. A 2-block-high tunnel has no room to jump (the player is 1.8
        blocks tall and a jump lifts it about 1.25 blocks).
        """

        if item in self.placed_here:
            return True

        if self.place_below(item, report=False):
            return True

        if self.done:
            return False

        return self.place_in_front(item)

    def collect_placed(self, item, max_steps=200):
        """
        Mine a block we placed (under the feet or in front) until `item` is
        back in the inventory. Used to take the crafting table along; callers
        treat failure as non-fatal.
        """

        where = self.placed_here.pop(item, "below")

        if where == "front":
            # Still facing the way it was placed.
            self.look_front_down()
        else:
            self.look_down()

        before = self.count(item)

        for _ in range(max_steps):
            self.step("attack")

            if self.count(item) > before:
                return True

            if self.done:
                return False

        self.log("  could not recover {} (will craft another if needed)".format(item))
        return False

    # Stages

    def craft_wood(self):
        """
        Planks, sticks and a table -> place the table -> wooden pickaxe, equipped.
        """

        # Let the inventory settle after the handoff.
        self.wait(20)

        have_materials = (
            self.ensure_sticks(2)
            and self.ensure_table_item()
            and self.ensure_planks(3)
        )

        if not have_materials:
            return False

        # Dig a 1-block hole for the table, as in the baseline.
        self.look_down()
        self.repeat("attack", 20)
        self.wait(10)

        if not self.place_here("crafting_table"):
            return False

        if not self.nearby("nearbyCraft", "wooden_pickaxe"):
            return self.fail("nearbyCraft wooden_pickaxe")

        return self.equip("wooden_pickaxe")

    def nudge_in(self, dig_steps=30):
        """
        Stalled while hanging on the edge of the hole (hitbox half on the
        neighbouring block). Step toward each side in turn; moving off the
        neighbour drops the agent into the hole. Returns True as soon as
        digging yields an item again.
        """

        before = sum(self.inventory().values())
        self.look_down()

        for _ in range(4):
            self.repeat("forward", 3)
            self.repeat("attack", dig_steps)

            if sum(self.inventory().values()) > before:
                return True

            if self.done:
                return False

            self.repeat("back", 3)
            self.repeat("camera:[0,10]", 9)   # quarter turn

        return False

    def relocate(self, turn_steps=9, walk_steps=25):
        """
        Dig made no progress: turn about 90 degrees, walk off, and re-equip.
        """

        self.look_level()
        self.repeat("camera:[0,10]", turn_steps)
        self.repeat("forward jump", walk_steps)
        self.equip_best_pickaxe()

    def get_stone(self, max_steps=1000, stall_steps=60, max_recoveries=6):
        """
        Dig straight down until there is enough cobblestone for the stone tools.

        If no item count changes for stall_steps steps, nothing is being
        broken, so log the state and move somewhere else.
        """

        if not self.equip_best_pickaxe():
            return False

        self.placed_here.clear()
        self.look_down()

        target = stages.COBBLE_FOR_STONE_TOOLS
        last_total = sum(self.inventory().values())
        last_change = 0
        recoveries = 0

        for i in range(max_steps):
            self.step("attack")

            if self.count("cobblestone") >= target:
                return True

            if self.done:
                return False

            total = sum(self.inventory().values())

            if total != last_total:
                last_total = total
                last_change = i
            elif i - last_change >= stall_steps:
                recoveries += 1
                self.log("  get_stone stalled at step {} (recovery {}): equipped={} inventory={}".format(
                    i, recoveries, self.equipped(), self.inventory()))

                if recoveries > max_recoveries:
                    break

                if not self.nudge_in():
                    self.relocate()
                    self.look_down()

                total = sum(self.inventory().values())
                last_total = total
                last_change = i

        return self.fail("dig for cobblestone ({} of {})".format(self.count("cobblestone"), target))

    def craft_stone(self):
        """
        Place the table -> stone pickaxe (+ furnace) -> equip -> take the table back.
        """

        self.wait(5)

        have_materials = (
            self.ensure_sticks(2)
            and self.ensure_table_item()
        )

        if not have_materials:
            return False

        if not self.place_here("crafting_table"):
            return False

        if not self.nearby("nearbyCraft", "stone_pickaxe"):
            return self.fail("nearbyCraft stone_pickaxe")

        if self.count("furnace") < 1:
            if not self.nearby("nearbyCraft", "furnace"):
                self.log("  furnace not crafted here; craft_iron will try again")

        if not self.equip("stone_pickaxe"):
            return False

        self.collect_placed("crafting_table")
        self.look_level()
        return True

    def craft_iron(self):
        """
        Place the furnace -> smelt 3 ingots -> place the table -> iron pickaxe, equipped.
        """

        self.wait(5)

        have_materials = (
            self.ensure_sticks(2)
            and self.ensure_table_item()
        )

        if not have_materials:
            return False

        if "furnace" not in self.placed_here:
            if self.count("furnace") < 1:
                # A furnace needs a placed table: place it, craft, take the table back.
                if self.count("cobblestone") < 8:
                    return self.fail("no furnace and fewer than 8 cobblestone")

                if not self.place_here("crafting_table"):
                    return False

                if not self.nearby("nearbyCraft", "furnace"):
                    return self.fail("nearbyCraft furnace")

                if not self.collect_placed("crafting_table"):
                    if not self.ensure_table_item():
                        return False

            if not self.place_here("furnace"):
                return False

        while self.count("iron_ingot") < stages.IRON_FOR_PICKAXE:
            if self.count("iron_ore") < 1:
                return self.fail("out of iron ore")

            # Fuel: coal if we have it, otherwise a plank.
            if self.count("coal") < 1:
                if not self.ensure_planks(1):
                    return False

            if not self.nearby("nearbySmelt", "iron_ingot"):
                return self.fail("nearbySmelt iron_ingot")

        if not self.place_here("crafting_table"):
            return False

        if not self.nearby("nearbyCraft", "iron_pickaxe"):
            return self.fail("nearbyCraft iron_pickaxe")

        if not self.equip("iron_pickaxe"):
            return False

        self.look_level()
        return True

    def run(self, stage):
        """
        Run one scripted stage; returns True if it finished.
        """

        self.last_failure = None

        handlers = {
            stages.CRAFT_WOOD: self.craft_wood,
            stages.GET_STONE: self.get_stone,
            stages.CRAFT_STONE: self.craft_stone,
            stages.CRAFT_IRON: self.craft_iron,
        }

        return handlers[stage]()

    def prepare_learned(self, stage):
        """
        Before handing over to a learned policy: best pickaxe in hand, camera level.
        """

        # The policy may walk away from blocks we placed.
        self.placed_here.clear()

        if stage != stages.CHOP:
            self.equip_best_pickaxe()

        self.look_level()
