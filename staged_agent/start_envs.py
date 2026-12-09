"""
Other starting conditions, for cheaper tests of later stages.

    spawn       MineRLObtainDiamond-v0 as is (empty inventory).
    find_iron   The same environment (worlds, rewards, time limit, observations),
                but the agent starts with what a full run holds when craft_wood
                is done: a wooden pickaxe, a crafting table, 3 logs, 3 planks and
                2 sticks. So every episode runs get_stone -> craft_stone ->
                find_iron, and find_iron starts where it does in a full run (at the
                bottom of the shaft the controller dug), a few hundred steps in.
    find_diamond  The same environment, but the agent starts at spawn holding an
                iron pickaxe (and a stone pickaxe, as a full run would). The
                inventory means find_diamond at once: the controller digs straight
                down to bedrock from the surface, then the find_diamond policy runs.

Only 15-20% of full runs reach find_iron; with the find_iron start nearly every
episode does. Use it to compare find_iron policies on the same seeds. The time left
for find_iron is larger than in a full run (it starts about 2,000 steps earlier),
so report final results from full runs. The same holds for find_diamond, which
only about 5% of full runs reach: its start gives it nearly the whole episode.

minerl is only imported when an environment is made, so this module can be
imported by the tests without MineRL.
"""

START_CHOICES = ("spawn", "find_iron", "find_diamond")

# What a full run holds after craft_wood (6 logs chopped: 3 logs became planks for
# the table, 4 sticks and the wooden pickaxe). The table is in the inventory here;
# in a full run it is placed under the feet and get_stone digs it back up first.
FIND_IRON_START_ITEMS = [
    dict(type="wooden_pickaxe", quantity=1),
    dict(type="crafting_table", quantity=1),
    dict(type="log", quantity=3),
    dict(type="planks", quantity=3),
    dict(type="stick", quantity=2),
]

# What find_diamond needs: the iron pickaxe. The stone pickaxe is what a full run
# also still holds (and the fallback if the iron one wears out).
FIND_DIAMOND_START_ITEMS = [
    dict(type="iron_pickaxe", quantity=1),
    dict(type="stone_pickaxe", quantity=1),
]

START_ITEMS = {"find_iron": FIND_IRON_START_ITEMS, "find_diamond": FIND_DIAMOND_START_ITEMS}


def make_start_env(start):
    """
    The MineRL environment (without gym's time limit) for a start in START_CHOICES
    other than "spawn".
    """

    if start not in START_ITEMS:
        raise ValueError("unknown start {!r}; choose from {}".format(start, START_CHOICES))

    # Importing minerl registers its environments with gym.
    import minerl  # noqa: F401
    from minerl.herobraine.env_specs.obtain_specs import ObtainDiamond
    from minerl.herobraine.hero import handlers

    items = START_ITEMS[start]
    name = "MineRLObtainDiamond{}Start-v0".format("".join(w.title() for w in start.split("_")))

    class StageStart(ObtainDiamond):
        def __init__(self):
            super().__init__(dense=False)
            self.name = name

        def create_agent_start(self):
            return [handlers.SimpleInventoryAgentStart(items)]

    return StageStart().make()
