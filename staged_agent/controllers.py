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

Water: before the table is placed (craft_wood) and before each dig (get_stone)
the agent looks straight down and checks its view for water (in_water). In
water it swims toward the least watery direction until the ground below is
dry (leave_water), because a table placed in water and a hole dug there fill
with water, and digging under water is 5 to 25 times slower.

Table after chopping: craft_wood places the table in front, trying up to 4
directions, and under the feet only as a last resort. Placing under the feet
needs a full jump; under a low canopy the jump falls short and the table can
go into the space the agent still occupies, leaving it stuck inside its own
table (seen in the dropin210 videos). Other stages still place under the
feet first (place_here).

Dropping in: the player is 0.6 blocks wide and a dug hole 1 block wide, so it
only falls into the hole under its crosshair when its center is within 0.2 of
the hole's center. Otherwise it stands on the edge, keeps digging below
itself, and the items fall to the bottom out of reach. When digging stalls,
get_stone first shuffles in a small square spiral (drop_in): once the body
lines up with the hole it falls in and cannot walk back out.
"""

import stages

# drop_in: a square spiral of short moves around where the agent stands, legs
# growing by one step every two legs (42 steps). In a simple model of walking
# on grass (top speed ~0.22 blocks per step, any facing angle to the block
# grid) it passes over the drop-in window from 99.6% of standing positions.
SHUFFLE = [("forward", 1), ("right", 1), ("back", 2), ("left", 2),
           ("forward", 3), ("right", 3), ("back", 4), ("left", 4),
           ("forward", 5), ("right", 5), ("back", 6), ("left", 6)]

from env_components import (
    WATER_BLUENESS,
    blueness,
    lower_blue_share,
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

    def __init__(self, env, raw_obs_wrapper, log=print, clock=None):
        # Environment that takes MineRL dictionary actions.
        self.env = env

        # Wrapper holding the latest full observation (inventory, equipped item).
        self.raw = raw_obs_wrapper

        self.log = log
        self.steps = 0
        self.done = False
        self.last_failure = None

        # Episode step number for the water record (lines up with video frames).
        # Without a clock, the controller's own step count is used.
        if clock is None:
            clock = lambda: self.steps
        self.clock = clock

        # Blocks we placed and are still next to: item -> "below" or "front".
        self.placed_here = {}

        # Water record for the results CSV:
        #   checks:  [step, where, blueness, in water] for every check
        #   escapes: [start step, end step, "land" or "gave up"] for every leave_water
        self.water = {"checks": [], "escapes": []}

        # Table placement in craft_wood, one entry per placement for the results CSV:
        #   [step, "front" / "below" / "failed", directions tried, taken back (True/False, None if below)]
        self.table_place = []

        # drop_in record for the results CSV: [start step, end step, "in" or "not in"]
        self.drop_ins = []

        # dig_to_bedrock record for the results CSV:
        #   [start step, end step, "bedrock" / "step limit" / "episode ended", items gained, shuffles in]
        self.descents = []

    # Reading the observation

    def inventory(self):
        return inventory_snapshot(self.raw.last_raw_observation)

    def count(self, item):
        return self.inventory().get(item, 0)

    def equipped(self):
        return equipped_item_snapshot(self.raw.last_raw_observation)

    def pov(self):
        observation = self.raw.last_raw_observation

        if observation is None:
            return None

        return observation.get("pov")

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

    def place_in_front(self, item, attempts=2, clear_steps=40, report=True, clear_first=True):
        """
        Place `item` on the floor directly ahead, after mining whatever is
        there at foot level. Needs no headroom.

        Turns 90 degrees for each block already placed in front, so placing
        a table never mines out the furnace.

        clear_first=False (on the surface): the first try places without
        clearing. There the crosshair is on the ground about a block ahead,
        and clearing digs it out, so the table lands in the hole, where the
        same aim no longer reaches it (seen in the front210 videos).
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

        for attempt in range(attempts):
            # Open the space ahead (harmless if it is already open).
            if clear_first or attempt:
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

        if report:
            return self.fail("place {} (under the feet and in front)".format(item))

        self.log("  could not place {} in front".format(item))
        return False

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

    def place_after_chop(self, item, directions=4):
        """
        craft_wood's placement: in front first, in up to `directions`
        directions 90 degrees apart (right after chopping the agent faces the
        trunk, which a 40-step clear cannot break). Under the feet only as a
        last resort, after digging a 1-block hole for it. Recorded in
        self.table_place.
        """

        if item in self.placed_here:
            return True

        start = self.clock()

        for turn in range(directions):
            if turn:
                self.repeat("camera:[0,10]", 9)

            if self.place_in_front(item, report=False, clear_first=False):
                self.table_place.append([start, "front", turn + 1])
                return True

            if self.done:
                return False

        self.log("  trying {} under the feet".format(item))
        self.look_down()
        self.repeat("attack", 20)
        self.wait(10)

        if self.place_below(item, report=False):
            self.table_place.append([start, "below", directions, None])
            return True

        self.table_place.append([start, "failed", directions, None])

        if self.done:
            return False

        return self.fail("place {} (under the feet and in front)".format(item))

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

        # Not in water: the table would go under water and digging there fails.
        self.look_down()

        if self.in_water("craft_wood"):
            self.leave_water()

        if not self.place_after_chop("crafting_table"):
            return False

        if not self.nearby("nearbyCraft", "wooden_pickaxe"):
            return self.fail("nearbyCraft wooden_pickaxe")

        if not self.equip("wooden_pickaxe"):
            return False

        # Take a table placed in front along (craft_stone needs one; if it does
        # not come back, craft_stone crafts another). A table under the feet is
        # mined first thing in get_stone, as before.
        if self.placed_here.get("crafting_table") == "front":
            taken = self.collect_placed("crafting_table")

            if self.table_place and len(self.table_place[-1]) == 3:
                self.table_place[-1].append(taken)

        return True

    def total_items(self):
        return sum(self.inventory().values())

    def climb_out(self, steps=40):
        """
        Leave the current spot: turn 90 degrees from the last direction, then hold
        forward + jump (climbs out of a shallow hole one block at a time, swims in water).
        """

        self.look_level()
        self.repeat("camera:[0,10]", 9)
        self.repeat("forward jump", steps)
        self.wait(10)

    def in_water(self, where):
        """
        True if the view shows water (see WATER_BLUENESS). Call it while looking
        straight down. Every check is recorded in self.water.
        """

        pov = self.pov()

        if pov is None:
            return False

        score = blueness(pov)
        wet = score >= WATER_BLUENESS
        self.water["checks"].append([self.clock(), where, int(round(score)), wet])
        return wet

    def leave_water(self, legs=6, leg_steps=40):
        """
        Swim to dry ground. Each leg: look level, look around in 4 directions
        (90 degrees apart), swim toward the one whose lower view has the least
        water in it, then look down and check again. Jump is held while looking
        around, so the agent stays at the surface (under water every direction
        looks the same). Ends looking straight down. Returns True on dry ground;
        after `legs` legs in water it gives up and the caller carries on there.
        About 150 steps per leg.
        """

        start = self.clock()
        self.log("  water under the feet; swimming to dry ground")

        for leg in range(1, legs + 1):
            self.repeat("camera:[-10,0] jump", 18)
            self.repeat("camera:[10,0] jump", 9)

            shares = []
            for _ in range(4):
                pov = self.pov()
                shares.append(lower_blue_share(pov) if pov is not None else 1.0)
                self.repeat("camera:[0,10] jump", 9)

            # Four turns of 90 degrees: facing the first direction again.
            best = shares.index(min(shares))
            self.repeat("camera:[0,10] jump", 9 * best)
            self.repeat("forward jump", leg_steps)
            self.look_down()

            if self.done:
                self.water["escapes"].append([start, self.clock(), "episode ended"])
                return False

            if not self.in_water("leave_water"):
                self.water["escapes"].append([start, self.clock(), "land"])
                self.log("  on dry ground after {} leg(s)".format(leg))
                return True

        self.water["escapes"].append([start, self.clock(), "gave up"])
        self.log("  still in water after {} legs; carrying on here".format(legs))
        return False

    def drop_in(self, settle_steps=15, record=True):
        """
        Shuffle into the hole under the crosshair (see SHUFFLE). Dropping in
        lands the agent on the items that fell to the bottom, so the inventory
        going up means it is in. Walls stop it from walking back out, so the
        rest of the spiral is harmless. Keeps looking down. Returns True if it
        dropped in. With record=False the shuffle is left out of self.drop_ins
        (dig_to_bedrock keeps its own count).
        """

        start, items = self.clock(), self.total_items()
        self.log("  digging stalled; shuffling to drop into the hole")
        dropped = False

        for move, steps in SHUFFLE:
            self.repeat(move, steps)

            if self.done:
                break

            if self.total_items() > items:
                dropped = True
                break

        # A fall of a few blocks and the pickup take a few steps.
        if not dropped and not self.done:
            self.wait(settle_steps)
            dropped = self.total_items() > items

        if record:
            self.drop_ins.append([start, self.clock(), "in" if dropped else "not in"])

        if dropped:
            self.log("  dropped into the hole")

        return dropped

    def get_stone(self, max_steps=1000, stall_steps=200, attempts=3):
        """
        Dig straight down until there is enough cobblestone for the stone tools.

        The first block broken is usually the table we stand on, which drops
        back into the inventory.

        Each dig starts with a water check; in water the agent swims to dry
        ground first (leave_water).

        If nothing new reaches the inventory for stall_steps steps, digging is
        stuck (in water mining is about 25 times slower; standing on the edge of
        the hole, the agent digs out of reach). Then, once per spot, shuffle to
        drop into the hole (drop_in) and keep digging there; otherwise climb
        out, move to a new spot and dig again, up to `attempts` times. Normal digging never pauses
        that long: the table takes about 75 steps, stone about 23 per block.
        """

        if not self.equip_best_pickaxe():
            return False

        # Digging breaks whatever we stand on.
        self.placed_here.clear()

        target = stages.COBBLE_FOR_STONE_TOOLS

        for attempt in range(1, attempts + 1):
            if attempt > 1:
                self.log("  digging stalled; moving to a new spot (attempt {} of {})".format(attempt, attempts))
                self.climb_out()

                if self.done:
                    return False

            self.look_down()

            # Dig on dry ground only (a table left in water stays behind;
            # craft_stone crafts another).
            if self.in_water("get_stone"):
                self.leave_water()

            items = self.total_items()
            steps_without_progress = 0
            shuffled = False

            for _ in range(max_steps):
                self.step("attack")

                if self.count("cobblestone") >= target:
                    return True

                if self.done:
                    return False

                now = self.total_items()

                if now > items:
                    items = now
                    steps_without_progress = 0
                else:
                    steps_without_progress += 1

                if steps_without_progress >= stall_steps:
                    # Standing on the edge of the hole? Once per spot, shuffle in.
                    if shuffled:
                        break

                    shuffled = True

                    if not self.drop_in():
                        break

                    if self.count("cobblestone") >= target:
                        return True

                    items = self.total_items()
                    steps_without_progress = 0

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

    def dig_to_bedrock(self, max_steps=1500, stall_steps=100):
        """
        Dig straight down until the floor stops breaking. That floor is
        bedrock (y 0-4), inside the band where diamond ore generates (y 0-15).
        Observations carry no height, so the unbreakable floor is the depth gauge.

        With the iron pickaxe stone takes about 8 steps a block; the table and
        furnace craft_iron left under the feet take about 75 and 18. If nothing
        new reaches the inventory for stall_steps steps, the agent may be on the
        edge of its hole: shuffle in (drop_in) and carry on. A stall the shuffle
        does not fix is taken as bedrock. Obsidian (the iron pickaxe cannot
        break it) and deep water (mining 5-25 times slower) look the same.

        Breaking into lava on the way down kills the agent: the record counts
        it. Breaking diamond ore on the way down ends the episode with the diamond.
        Starting in water (from the surface, with the find_diamond start), it
        swims to dry ground first, as craft_wood does.

        Recorded in self.descents (see __init__). Ends looking straight down;
        returns True at bedrock.
        """

        start = self.clock()
        self.log("  digging down to bedrock")
        self.placed_here.clear()
        self.look_down()

        if self.in_water("dig_to_bedrock"):
            self.leave_water()
            self.look_down()

        start_items = self.total_items()

        items = start_items
        steps_without_progress = 0
        shuffles_in = 0
        outcome = "step limit"

        for _ in range(max_steps):
            self.step("attack")

            if self.done:
                outcome = "episode ended"
                break

            now = self.total_items()

            if now > items:
                items = now
                steps_without_progress = 0
                continue

            steps_without_progress += 1

            if steps_without_progress >= stall_steps:
                if self.drop_in(record=False):
                    shuffles_in += 1
                    items = self.total_items()
                    steps_without_progress = 0
                    continue

                outcome = "episode ended" if self.done else "bedrock"
                break

        gained = self.total_items() - start_items

        # Stopped in water? Recorded with the other water checks.
        if not self.done:
            self.in_water("bedrock")

        self.descents.append([start, self.clock(), outcome, gained, shuffles_in])

        if outcome == "bedrock":
            self.log("  reached bedrock after {} blocks".format(gained))
        elif outcome == "step limit":
            self.log("  still digging after {} steps ({} blocks); find_diamond starts here".format(max_steps, gained))

        return outcome == "bedrock"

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
        The first time find_diamond starts, dig down to bedrock first: diamond
        ore is only at y 0-15.
        """

        # The policy may walk away from blocks we placed.
        self.placed_here.clear()

        if stage != stages.CHOP:
            self.equip_best_pickaxe()

        if stage == stages.FIND_DIAMOND and not self.descents and not self.done:
            self.dig_to_bedrock()

        if self.done:
            return

        self.look_level()
