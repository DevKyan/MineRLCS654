"""
Other starting conditions, for cheaper tests of later stages.

    spawn       MineRLObtainDiamond-v0 as is (empty inventory).
    find_iron   The same environment (worlds, rewards, time limit, observations),
                but the agent starts with what a full run holds when craft_wood
                is done: a wooden pickaxe, a crafting table, 3 logs, 3 planks and
                2 sticks. So every episode runs get_stone -> craft_stone ->
                find_iron, and find_iron starts where it does in a full run (at the
                bottom of the shaft the controller dug), a few hundred steps in.

Only 15-20% of full runs reach find_iron; here nearly every episode does. Use it
to compare find_iron policies on the same seeds. The time left for find_iron is
larger than in a full run (it starts about 2,000 steps earlier), so report final
results from full runs.

minerl is only imported when an environment is made, so this module can be
imported by the tests without MineRL.
"""

START_CHOICES = ("spawn", "find_iron")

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


def make_start_env(start):
    """
    The MineRL environment (without gym's time limit) for a start in START_CHOICES
    other than "spawn".
    """

    if start != "find_iron":
        raise ValueError("unknown start {!r}; choose from {}".format(start, START_CHOICES))

    # Importing minerl registers its environments with gym.
    import minerl  # noqa: F401
    from minerl.herobraine.env_specs.obtain_specs import ObtainDiamond
    from minerl.herobraine.hero import handlers

    class FindIronStart(ObtainDiamond):
        def __init__(self):
            super().__init__(dense=False)
            self.name = "MineRLObtainDiamondFindIronStart-v0"

        def create_agent_start(self):
            return [handlers.SimpleInventoryAgentStart(FIND_IRON_START_ITEMS)]

    return FindIronStart().make()
