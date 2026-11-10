# Trained BC models

| File | Stage | Trained on | Notes |
|---|---|---|---|
| `chop_all.pth` | chop | Treechop + ObtainDiamond + ObtainIronPickaxe chop segments, per-frame labels | Best chop model so far: reached `craft_wood` in 11 of 30 episodes |
| `iron_all.pth` | find_iron | ObtainDiamond + ObtainIronPickaxe find_iron segments, per-frame labels | Used in the first run to craft an iron pickaxe (seed 30) |

Both are `state_dict` files for the `NatureCNN` in `bc_agent.py` (7 actions, 64x64 RGB input).
`run_agent.py test` uses them by default.

Copy them in from your training outputs:

    cp bc-training/outputs/bc/chop/chop_all/model.pth models/chop_all.pth
    cp bc-training/outputs/bc/find_iron/iron_all/model.pth models/iron_all.pth
