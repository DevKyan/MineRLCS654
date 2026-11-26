"""
Test-only stand-in for MineRLObtainDiamond-v0. It checks control flow, not
Minecraft physics: break times, ore frequency and reach are made up.

Modelled:
  - inventory, 2x2 crafting, nearbyCraft / nearbySmelt (need a placed table / furnace)
  - a column under the player: placed blocks, then 3 dirt, then stone down to
    bedrock (bedrock_depth blocks below the surface; None: stone forever).
    Bedrock never breaks.
  - looking down + attack breaks the block below (stone needs a pickaxe)
  - looking level + attack: chops at the surface; finds iron (stone pickaxe) or
    diamond (iron pickaxe) underground
  - competition rewards, once per item; diamond = 1024 and ends the episode
  - water (optional): the episode starts in water. Looking down, the view is
    water-blue; looking level, the lower half is water-blue except toward land.
    Nothing under the feet breaks while in water. "shore": 20 forward steps
    toward land (facing yaw 90) reach dry ground; "lake": there is no land.
  - ceiling (optional): that many leaf blocks above the starting spot (6
    attack steps each, looking straight up). Looking up shows leaves while any
    are left, else sky. Placing a table under the feet with leaves still above
    wedges the agent, as in the videos: nothing under it breaks and walking
    does not move it. Walking before that leaves the ceiling behind.
  - surface pit: on the surface, attacking the open ground ahead (looking
    60 degrees down) for 15 steps digs a pit there. A table placed into the
    pit is out of the same aim's reach (the attack hits the pit's far side).
  - blocked_front (optional): at the start, the first N directions (yaw 0,
    90, ...) have a log at knee height ahead (a 40-step clear does not break
    it), so a table cannot go in front there.
  - edge (optional): at the first N spots dug at, the player stands on the
    edge of its hole (center 0.35 / -0.3 blocks off the hole's center). The
    table on top still comes back, but blocks dug below it fall to the bottom
    out of reach of pickup, and after 2 of them the bottom is out of reach.
    Short moves without jump shift the player 0.2 blocks per step; once its
    center is within 0.2 of the hole's center it drops in and picks them up;
    then the hole's walls stop short moves (it only leaves with forward + jump).
    Elsewhere forward (with or without jump) walks to a new spot, as before.
Real-environment quirks kept on purpose:
  - inventory and equipped item show up one step late
  - crafting while looking exactly straight down fails
  - moving the camera resets attack progress
"""

import numpy as np

REWARDS = {"log": 1, "planks": 2, "stick": 4, "crafting_table": 4, "wooden_pickaxe": 8,
           "cobblestone": 16, "furnace": 32, "stone_pickaxe": 32, "iron_ore": 64,
           "iron_ingot": 128, "iron_pickaxe": 256}
DIAMOND_REWARD = 1024
ITEMS = ["coal", "cobblestone", "crafting_table", "dirt", "furnace", "iron_axe", "iron_ingot",
         "iron_ore", "iron_pickaxe", "log", "planks", "stick", "stone", "stone_axe",
         "stone_pickaxe", "torch", "wooden_axe", "wooden_pickaxe"]
CRAFT = {"planks": ({"log": 1}, 4), "stick": ({"planks": 2}, 4), "crafting_table": ({"planks": 4}, 1)}
NEARBY_CRAFT = {"wooden_pickaxe": ({"planks": 3, "stick": 2}, 1),
                "stone_pickaxe": ({"cobblestone": 3, "stick": 2}, 1),
                "iron_pickaxe": ({"iron_ingot": 3, "stick": 2}, 1),
                "furnace": ({"cobblestone": 8}, 1)}
BREAK_TICKS = {"crafting_table": 75, "furnace": 75, "dirt": 15, "stone": 23}
PICKAXES = ("wooden_pickaxe", "stone_pickaxe", "iron_pickaxe")
WATER_RGB = (61, 69, 129)       # water seen from above in the digvid40 videos
GRASS_RGB = (73, 96, 47)
SKY_RGB = (110, 140, 200)       # straight up at open sky
LEAVES_RGB = (24, 38, 14)       # straight up at canopy
LEAF_TICKS = 6
LAND_QUADRANT = 1               # land lies toward yaw 90 ("shore")
STROKES_TO_LAND = 20
EDGE_OFFSET = (0.35, -0.3)      # player center vs hole center, blocks
SHUFFLE_STEP = 0.2
EDGE_REACH = 2                  # blocks dug from the edge before the bottom is out of reach


class MockActionSpace:
    def noop(self):
        return {"attack": 0, "back": 0, "forward": 0, "jump": 0, "left": 0, "right": 0,
                "sneak": 0, "sprint": 0, "camera": [0, 0], "craft": "none",
                "nearbyCraft": "none", "nearbySmelt": "none", "place": "none", "equip": "none"}


class MockMineRL:
    def __init__(self, table_drops_itself=True, place_always_fails=False,
                 ticks_per_log=60, blocks_per_ore=9, ticks_per_diamond=400, stone_pickaxe_uses=None,
                 stuck_digging=0, water=None, ceiling=0, edge=0, blocked_front=0, bedrock_depth=40):
        self.water = water                              # None, "shore" or "lake"
        self.ceiling = ceiling                          # leaf blocks above the start
        self.edge = edge                                # spots where the player stands on the edge
        self.blocked_front = blocked_front              # directions blocked by a log at the start
        self.bedrock_depth = bedrock_depth              # depth of the unbreakable floor (None: none)
        self.table_drops_itself = table_drops_itself
        self.place_always_fails = place_always_fails
        self.ticks = {"log": ticks_per_log, "diamond": ticks_per_diamond}
        self.blocks_per_ore = blocks_per_ore            # tunnelling: every Nth stone block is iron ore
        self.stone_pickaxe_uses = stone_pickaxe_uses    # None: never wears out
        self.stuck_digging = stuck_digging              # the first N spots dug at won't break (like water)
        self.observation_space = {"pov": "64x64x3 image"}
        self.action_space = MockActionSpace()
        self.seeded_with = None

    def seed(self, seed=None):
        self.seeded_with = seed

    def close(self):
        pass

    # ----------------------------------------------------------------- helpers

    def _pov(self):
        pov = np.zeros((64, 64, 3), dtype=np.uint8)
        if self.pitch <= -80:
            pov[:] = LEAVES_RGB if self.above else SKY_RGB
        elif self.wet:
            if self.pitch >= 80:
                pov[:] = WATER_RGB
            elif abs(self.pitch) < 30:
                toward_land = self.water == "shore" and self._quadrant() == LAND_QUADRANT
                pov[32:] = GRASS_RGB if toward_land else WATER_RGB
        return pov

    def _obs(self):
        return {"pov": self._pov(),
                "inventory": dict(self._shown_inventory),
                "equipped_items": {"mainhand": {"type": self._shown_equipped}}}

    def _has(self, needs):
        return all(self.inv[k] >= v for k, v in needs.items())

    def _make(self, recipe):
        needs, amount = recipe
        if not self._has(needs):
            return
        for k, v in needs.items():
            self.inv[k] -= v
        return amount

    def _below(self):
        if self.placed:
            return self.placed[-1]
        if self.bedrock_depth is not None and self.depth >= self.bedrock_depth:
            return "bedrock"
        return "dirt" if self.depth < 3 else "stone"

    # ------------------------------------------------------------------- API

    def reset(self):
        self.inv = {k: 0 for k in ITEMS}
        self.equipped = "air"
        self.pitch, self.t, self.jumped_at = 0.0, 0, -100
        self.depth, self.placed, self.near = 0, [], set()
        self.progress, self.rewarded, self.done = 0, set(), False
        self.yaw, self.in_tunnel = 0.0, False
        self.front = {q: "log" for q in range(self.blocked_front)}   # facing quadrant -> block ahead
        self.mined, self.pickaxe_uses, self.pickaxes_broken = 0, 0, 0
        self.stuck_left, self.spot_stuck, self.moved = self.stuck_digging, False, True
        self.wet, self.strokes = self.water is not None, 0
        self.above, self.wedged = self.ceiling, False
        self.edge_left, self.hanging, self.off, self.held, self.hang_dug = self.edge, False, [0.0, 0.0], {}, 0
        self.in_hole = False
        self._shown_inventory, self._shown_equipped = dict(self.inv), self.equipped
        return self._obs()

    def _quadrant(self):
        return int(round(self.yaw / 90.0)) % 4

    def _shuffle(self, a):
        """A short move while standing on the edge of the hole."""
        fx, fz = [(0, 1), (1, 0), (0, -1), (-1, 0)][self._quadrant()]   # forward, grid coordinates
        rx, rz = fz, -fx                                                   # right
        ahead, side = a["forward"] - a["back"], a["right"] - a["left"]
        self.off[0] = round(self.off[0] + SHUFFLE_STEP * (ahead * fx + side * rx), 6)
        self.off[1] = round(self.off[1] + SHUFFLE_STEP * (ahead * fz + side * rz), 6)
        if abs(self.off[0]) < 0.2 and abs(self.off[1]) < 0.2:   # the body fits: drops in
            self.hanging, self.in_hole = False, True
            for item, n in self.held.items():
                self.inv[item] += n
            self.held = {}

    def _front(self):
        """Block ahead at foot level: solid stone underground, open air on the surface."""
        return self.front.get(self._quadrant(), "stone" if self.depth >= 3 else "open")

    def step(self, a):
        assert not self.done, "step after done"
        self.t += 1
        before = dict(self.inv)
        reward = 0.0

        if a["camera"][0] or a["camera"][1]:
            self.pitch = float(np.clip(self.pitch + a["camera"][0], -90, 90))
            self.yaw += a["camera"][1]
            self.progress = 0
        if a["jump"]:
            self.jumped_at = self.t
        moving = a["forward"] or a["back"] or a["left"] or a["right"]
        if self.hanging and moving and not a["jump"]:
            self._shuffle(a)                    # a short move on the edge of the hole
        elif self.in_hole and moving and not a["jump"]:
            pass                                # the hole's walls
        elif a["forward"] and not self.wedged:  # walked off: placed blocks are left behind
            self.placed, self.near, self.front = [], set(), {}
            self.above = 0
            self.hanging, self.held, self.hang_dug, self.in_hole = False, {}, 0, False
            self.moved = True
            if self.wet and self.water == "shore" and self._quadrant() == LAND_QUADRANT:
                self.strokes += 1
                self.wet = self.strokes < STROKES_TO_LAND
            if self.depth >= 3:
                self.in_tunnel = True           # 2 blocks high: no room to jump-place
            else:
                self.depth = 0                  # climbed out of a shallow hole onto the surface

        if a["craft"] != "none" and a["craft"] in CRAFT:
            amount = self._make(CRAFT[a["craft"]])
            if amount:
                self.inv[a["craft"]] += amount
        if a["nearbyCraft"] != "none" and "crafting_table" in self.near and self.pitch < 90:
            amount = self._make(NEARBY_CRAFT[a["nearbyCraft"]])
            if amount:
                self.inv[a["nearbyCraft"]] += amount
        if a["nearbySmelt"] == "iron_ingot" and "furnace" in self.near and self.pitch < 90:
            fuel = "coal" if self.inv["coal"] else "planks"
            if self.inv["iron_ore"] and self.inv[fuel]:
                self.inv["iron_ore"] -= 1
                self.inv[fuel] -= 1
                self.inv["iron_ingot"] += 1
        if a["place"] != "none" and self.inv.get(a["place"], 0) >= 1 and not self.place_always_fails:
            item = a["place"]
            if self.pitch >= 80 and self.t - self.jumped_at <= 8 and not self.in_tunnel:
                self.inv[item] -= 1             # under the feet (needs room to jump)
                self.placed.append(item)
                self.near.add(item)
                self.wedged = self.wedged or self.above > 0
            elif 40 <= self.pitch <= 75 and self._front() in ("open", "pit"):
                self.inv[item] -= 1             # on the floor ahead (or down in a pit dug there)
                q = self._quadrant()
                self.front[q] = item if self.front.get(q, "open") == "open" else "pit:" + item
                self.near.add(item)
        if a["equip"] != "none" and self.inv.get(a["equip"], 0) >= 1:
            self.equipped = a["equip"]

        if a["attack"]:
            self.progress += 1
            if self.pitch >= 80:                # breaking the block under the player
                if self.moved:                  # first dig at a new spot
                    self.spot_stuck = self.stuck_left > 0
                    self.stuck_left = max(0, self.stuck_left - 1)
                    self.moved = False
                    self.hanging = self.edge_left > 0
                    self.edge_left = max(0, self.edge_left - 1)
                    self.off, self.held, self.hang_dug = list(EDGE_OFFSET), {}, 0
                block = self._below()
                can_break = (block != "stone" or self.equipped in PICKAXES) and block != "bedrock" \
                    and not self.spot_stuck \
                    and not self.wet and not self.wedged \
                    and not (self.hanging and not self.placed and self.hang_dug >= EDGE_REACH)
                if can_break and self.progress >= BREAK_TICKS[block]:
                    self.progress = 0
                    if self.placed:
                        self.placed.pop()
                        if block not in self.placed:
                            self.near.discard(block)
                        if block != "crafting_table" or self.table_drops_itself:
                            self.inv[block] += 1
                    else:
                        self.depth += 1
                        if self.depth >= 2:             # in a shaft: open above, the canopy is far up
                            self.above = 0
                        item = "cobblestone" if block == "stone" else "dirt"
                        if self.hanging:                # falls to the bottom, out of pickup reach
                            self.held[item] = self.held.get(item, 0) + 1
                            self.hang_dug += 1
                        else:
                            self.inv[item] += 1
            elif 40 <= self.pitch <= 75:        # the block ahead at foot level
                block, q = self._front(), self._quadrant()
                if block == "stone" and self.equipped in PICKAXES and self.progress >= BREAK_TICKS["stone"]:
                    self.progress = 0
                    self.front[q] = "open"
                    self.inv["cobblestone"] += 1
                elif block == "open" and self.depth == 0 and self.progress >= BREAK_TICKS["dirt"]:
                    self.progress = 0
                    self.front[q] = "pit"            # dug into the ground ahead
                elif block in ("crafting_table", "furnace") and self.progress >= BREAK_TICKS[block]:
                    self.progress = 0
                    self.front[q] = "open"
                    self.near.discard(block)
                    if block != "crafting_table" or self.table_drops_itself:
                        self.inv[block] += 1
            elif self.pitch <= -80:             # the block above the head
                if self.above and self.progress >= LEAF_TICKS:
                    self.progress = 0
                    self.above -= 1                  # leaves: nothing tracked drops
            elif abs(self.pitch) < 30:          # looking level
                if self.depth == 0 and self.progress >= self.ticks["log"]:
                    self.progress = 0
                    self.inv["log"] += 1
                elif self.depth >= 3 and self.equipped == "iron_pickaxe" \
                        and self.progress >= self.ticks["diamond"]:
                    self.progress = 0
                    reward += DIAMOND_REWARD
                    self.done = True
                elif self.depth >= 3 and self.equipped == "stone_pickaxe" \
                        and self.progress >= BREAK_TICKS["stone"]:
                    self.progress = 0                # tunnelling: one block mined
                    self.mined += 1
                    self.inv["iron_ore" if self.mined % self.blocks_per_ore == 0 else "cobblestone"] += 1
                    self.pickaxe_uses += 1
                    if self.stone_pickaxe_uses and self.pickaxe_uses >= self.stone_pickaxe_uses:
                        self.inv["stone_pickaxe"] -= 1      # worn out: gone from inventory and hand
                        self.equipped = "air"
                        self.pickaxe_uses = 0
                        self.pickaxes_broken += 1
        else:
            self.progress = 0

        for item, value in REWARDS.items():
            if self.inv[item] > before[item] and item not in self.rewarded:
                self.rewarded.add(item)
                reward += value

        obs = self._obs()                       # shows the inventory from before this step
        self._shown_inventory, self._shown_equipped = dict(self.inv), self.equipped
        return obs, reward, self.done, {}
