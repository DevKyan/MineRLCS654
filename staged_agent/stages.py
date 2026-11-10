"""
Stages of a diamond run and who owns each one.

    stage          owner        done when
    chop           learned      enough wood (CHOP_LOGS logs' worth)
    craft_wood     controller   wooden pickaxe crafted
    get_stone      controller   at least 11 cobblestone
    craft_stone    controller   stone pickaxe crafted
    find_iron      learned      at least 3 iron (ore + ingots)
    craft_iron     controller   iron pickaxe crafted
    find_diamond   learned      diamond (the environment ends the episode)

The current stage is decided from the inventory alone, never from the step
count or from what happened earlier. That lets the episode recover by itself:
if crafting fails and uses up wood, the inventory says "chop" again and the
chop policy takes over.
"""

CHOP = "chop"
CRAFT_WOOD = "craft_wood"
GET_STONE = "get_stone"
CRAFT_STONE = "craft_stone"
FIND_IRON = "find_iron"
CRAFT_IRON = "craft_iron"
FIND_DIAMOND = "find_diamond"

ORDER = [
    CHOP,
    CRAFT_WOOD,
    GET_STONE,
    CRAFT_STONE,
    FIND_IRON,
    CRAFT_IRON,
    FIND_DIAMOND,
]

# Stages run by a learned policy; all others are run by the controller.
LEARNED = (CHOP, FIND_IRON, FIND_DIAMOND)

# Stone pickaxe (3) + furnace (8).
COBBLE_FOR_STONE_TOOLS = 11

IRON_FOR_PICKAXE = 3


def wood_in_planks(inventory):
    """
    All wood the agent holds, counted in planks:
    log = 4, crafting table = 4, stick = 1/2.

    Crafting planks, sticks or a table leaves this number unchanged.
    Only placing a table or crafting a tool lowers it.
    """

    logs = inventory.get("log", 0)
    planks = inventory.get("planks", 0)
    tables = inventory.get("crafting_table", 0)
    sticks = inventory.get("stick", 0)

    return 4 * logs + planks + 4 * tables + sticks / 2.0


def current_stage(inventory, chop_logs):
    """
    Return the stage for this inventory.

    Later stages are checked first, so having a later item always wins
    (a stone pickaxe means find_iron even if the cobblestone ran out).
    """

    iron = inventory.get("iron_ore", 0) + inventory.get("iron_ingot", 0)

    if inventory.get("iron_pickaxe", 0) >= 1:
        return FIND_DIAMOND

    if iron >= IRON_FOR_PICKAXE:
        return CRAFT_IRON

    if inventory.get("stone_pickaxe", 0) >= 1:
        return FIND_IRON

    if inventory.get("cobblestone", 0) >= COBBLE_FOR_STONE_TOOLS:
        return CRAFT_STONE

    if inventory.get("wooden_pickaxe", 0) >= 1:
        return GET_STONE

    if wood_in_planks(inventory) >= 4 * chop_logs:
        return CRAFT_WOOD

    return CHOP


def stage_index(stage):
    """
    Position of a stage in ORDER (used to find the furthest stage reached).
    """

    return ORDER.index(stage)
