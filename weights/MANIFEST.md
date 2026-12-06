# Weights and data manifest

Every weight file tracked in git, and the large files kept out of git. sha256 values were
computed on 2026-12-05 from the files on the build machine. Check a download with `sha256sum <file>`.

## In git

| file | path | size | sha256 |
|---|---|---|---|
| `bc_all_s2_e6.pth` | `staged_agent/models/bc_all_s2_e6.pth` | 2.3 MB | `bef2caea1f1a724682968cab61390e5dcd4f69cc69af422e211694eafb0db866` |
| `chop_all.pth` | `staged_agent/models/chop_all.pth` | 2.3 MB | `e1cfdcdad22aef9e81eb900f9fff1c5412e1a1072a61412d928be8b96a3e225a` |
| `diamond_all.pth` | `staged_agent/models/diamond_all.pth` | 2.3 MB | `82506accacef8d2bc45c73de8a593d5b9c25212f61d767cf471fa7ccfa8041b7` |
| `iron_all.pth` | `staged_agent/models/iron_all.pth` | 2.3 MB | `f58629bc53ede53b00cce9ec535844610f4efd480a879021c7a4383adc38d0f6` |
| `iron_ppo_final.zip` | `staged_agent/models/iron_ppo/iron_ppo/iron_ppo_final.zip` | 7.2 MB | `5a3bc2ef68c4e9bf735847a7a6c9a220649ff9ceb92120c7193fe9b1daa51d74` |
| `another_potato.pth` | `standalone/another_potato.pth` | 2.3 MB | `4bc9bc3a941704021d5b4ae3f5ddbb926dad13cea3d3809e4848e6a99878f0e6` |
| `potato.zip` | `standalone/potato.zip` | 7.0 MB | `bbf6e9b66299fb98c03b7b05dfec619cbaec2adb1edc80e2578fccba2d4bbee2` |

Not in this repository, not needed to run anything in it (kept privately, on the build machine):

| file | path on build machine | size | sha256 | why not needed |
|---|---|---|---|---|
| `iron_all_bright.pth` | `staged_agent/models/iron_all_bright.pth` | 2.3 MB | `3c77d51c6403dd7a9ca982ac7f3867089000d256bd74262a8fb82667f9047f3c` | BC find_iron encoder on brightened frames, used only to initialise the macro PPO's encoder before training. Evaluation loads only `iron_ppo_final.zip`, which contains the trained encoder (`macro_agent.py` calls `IronPPO.load` on the zip and nothing else) |
| `ppo_diamond_wood.zip` | `staged_agent/models/ppo_diamond_wood.zip` | 7.0 MB | `977f14456586e321f39f2220cd45c184813deebad42ec4185991693b36b9d26e` | PPO chop model from the `ppo_attempt` branch (its 50-episode run, `baselines/full210/ppo_best_ppo_diamond_wood_50.csv`, is kept privately); no command in this repository uses it |

The comparison arms' `models/` folders (kept privately with the arms) hold byte-identical copies of `staged_agent/models/`.

### Trained BC models in `staged_agent/models/` (formerly `staged_agent/models/README.md`)

| File | Stage | Trained on | Notes |
|---|---|---|---|
| `chop_all.pth` | chop | Treechop + ObtainDiamond + ObtainIronPickaxe chop segments, per-frame labels | Best chop model so far: reached `craft_wood` in 11 of 30 episodes |
| `iron_all.pth` | find_iron | ObtainDiamond + ObtainIronPickaxe find_iron segments, per-frame labels | Used in the first run to craft an iron pickaxe (seed 30) |

Both are `state_dict` files for the `NatureCNN` in `bc_agent.py` (7 actions, 64x64 RGB input).
`run_agent.py test` uses them by default. Copy them in from your training outputs (from `staged_agent/`):

    cp bc-training/outputs/bc/chop/chop_all/model.pth models/chop_all.pth
    cp bc-training/outputs/bc/find_iron/iron_all/model.pth models/iron_all.pth

## Not in git (obtain from: TODO (Ryan fills link))

### Conda environment archive

TODO (Ryan): add the download link for `minerl-2021-py37.tar.gz` here.

The same environment, as a package list: `environment-py37.yml` in the repository root
(`conda env export -n minerl-2021-py37 --no-builds`, `prefix:` line removed). The root `Dockerfile`
unpacks this archive (`COPY minerl-2021-py37.tar.gz`), so it must sit next to the Dockerfile.

| path on build machine | size | sha256 |
|---|---|---|
| `~/minerl-diamond-project/minerl-2021-py37.tar.gz` | 2.52 GB | `98f809b64f4cdd84e3c311e4f3275902ad4e943d699262275d391a53b43df40c` |

### BC training caches (`datasets/bc_cache*`, built by `bc-training/baselines_2021/bc_data.py`)

Obtain from: TODO (Ryan fills link)

| path on build machine | size | sha256 |
|---|---|---|
| `~/minerl-diamond-project/datasets/bc_cache/diamond/action.npy` | 1.9 MB | `56a093b75b083b2f3b949924b6dc67e2be620b00350c53b490eaa22477f18ab0` |
| `~/minerl-diamond-project/datasets/bc_cache/diamond/info.json` | 0.0 MB | `a6b9148cc611d21a0500ec8d72b25f965b142ce0a4ed677d8efbe5b3340fec5b` |
| `~/minerl-diamond-project/datasets/bc_cache/diamond/pov.npy` | 2.86 GB | `32434250291b29c292353dd06aeb4a4571fe27395789049fcebf7cebfcb76f61` |
| `~/minerl-diamond-project/datasets/bc_cache/diamond/reward.npy` | 1.0 MB | `d986513ec77b2203010e69667738ec80fc94cf9f8a6de2576535a26de15e6286` |
| `~/minerl-diamond-project/datasets/bc_cache/diamond/segment_end.npy` | 0.2 MB | `3e4d8e57b09e50e5886df0fb07731dfaa8ea895615bf17882ce098d3c75501ea` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/diamond/action.npy` | 2.4 MB | `e23ceca15237dc61a4dd5eded1fc5555fc65cd35f019429484bea7cdd22045bd` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/diamond/info.json` | 0.0 MB | `d5d2a65a3ba2fe99da3fde126d610bec43e9cb3bfc33e36338192efd7c78e52a` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/diamond/pov.npy` | 3.56 GB | `07677498b71a580c0af9a9e3ebbac2df6ca3d614ebe357d31386b5f5f922f00d` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/diamond/raw_camera.npy` | 2.4 MB | `109b059236a1aa16163fe4ae665979ddaa1abbe4be6483e8b5040b65e0cb7593` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/diamond/raw_keys.npy` | 0.9 MB | `9b431ad535222f865b4cd5cb67a985bb67c67292136c37a5211c113f3593186d` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/diamond/reward.npy` | 1.2 MB | `bfd198af7531716ffc41262af4deb1aeb91676f46c6764796ca08bb8464cb23d` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/diamond/segment_end.npy` | 0.3 MB | `1a4490df88e47f94e512e1eb0e750bfb1aa6a7c2aca284b7ee0153066f552ed3` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/diamond/steps_to_gain.npy` | 2.4 MB | `83a66a9b208f1fb7942a9adf672d38d430482f18793949e4c597b4d5e61a514d` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/ironpickaxe/action.npy` | 3.0 MB | `6da72c9b0ceff8fbd62e0487819891149db232a1d8d11d0c49eb45c9f15fdefd` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/ironpickaxe/info.json` | 0.0 MB | `93123ad32085ca5b5a31b2550ac7a9520eba5fc8edc03b5356f8e46e6a4b8e16` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/ironpickaxe/pov.npy` | 4.57 GB | `fe1e4f61a33afc799eb67092c9963ebdf502af130a6721bf22e5422a19a5f960` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/ironpickaxe/raw_camera.npy` | 3.0 MB | `366572702e2835f127a84fc3078e193371f0ad2f9723af951ca2bdeddf4db4be` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/ironpickaxe/raw_keys.npy` | 1.1 MB | `a489bc76df4080762facc6950732f24cb43872e9b3f1d9169c376622c81fc9ff` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/ironpickaxe/reward.npy` | 1.5 MB | `a957ab04b9fd5592c64170f055602cd97a43f41b9aa03623a6ac1a5170e76d4b` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/ironpickaxe/segment_end.npy` | 0.4 MB | `e08bc7a60f84686b0efb69e043d2df3f9b2d8c0a61c8c714e29180a62b6339fa` |
| `~/minerl-diamond-project/datasets/bc_cache/find_iron/ironpickaxe/steps_to_gain.npy` | 3.0 MB | `f0c05b29981c2ab3b5aea2cd6c4807caf622d6565fd5aaeafec3f39863fab63a` |
| `~/minerl-diamond-project/datasets/bc_cache/ironpickaxe/action.npy` | 3.4 MB | `5da3bb23b06915defc125cd268089d0f3041defc824d53155f1b10791dcda10a` |
| `~/minerl-diamond-project/datasets/bc_cache/ironpickaxe/info.json` | 0.0 MB | `5853c9a8484047e0fc70e46bb586b2a5c18e49a97148cc706069c5fb43a91746` |
| `~/minerl-diamond-project/datasets/bc_cache/ironpickaxe/reward.npy` | 1.7 MB | `3b643f70eeea9699b56cf97f94e05d7f884a697833020d65967676f029ea3c3d` |
| `~/minerl-diamond-project/datasets/bc_cache/ironpickaxe/segment_end.npy` | 0.4 MB | `edb1776280e56e77ff21b3ad5ee0b3010be499ac3be8fb79a3ce1d8323eee6e1` |
| `~/minerl-diamond-project/datasets/bc_cache/treechop/action.npy` | 3.4 MB | `0b8b29a1a6be4f70b115bcd85d96521e56c8857be33c8bbe98c8349e38b8c8d1` |
| `~/minerl-diamond-project/datasets/bc_cache/treechop/info.json` | 0.0 MB | `439787b11f35852be22dc0073877aeb0d3457fb892b0ddc1e46d9314713ee457` |
| `~/minerl-diamond-project/datasets/bc_cache/treechop/reward.npy` | 1.7 MB | `8c979e2066a9be9ac7a12a9d90ecd87ada8c073a4bd137369a9e91d006ce0bc5` |
| `~/minerl-diamond-project/datasets/bc_cache/treechop/segment_end.npy` | 0.4 MB | `d80726a0846a6e426521d093f927cb0270d585c37ee6333970cffff913de5192` |
| `~/minerl-diamond-project/datasets/bc_cache_staged/chop/diamond/action.npy` | 1.4 MB | `b5a599d07f0b98cc49cce0123aeae4ade746bb76c0151f1e4077fc2911f7867d` |
| `~/minerl-diamond-project/datasets/bc_cache_staged/chop/diamond/info.json` | 0.0 MB | `397d240c9b573be0c4e1992b74c4f2a686bce875e34589cbf17dfdad31d304bf` |
| `~/minerl-diamond-project/datasets/bc_cache_staged/chop/diamond/pov.npy` | 2.08 GB | `6fd84cca0cf054227aca94ccaa24697fe825a4e3f903c03074972bb6667d9a37` |
| `~/minerl-diamond-project/datasets/bc_cache_staged/chop/diamond/reward.npy` | 0.7 MB | `d36a1854bd40ea782466fd2814328b6472507fefca9e92eeea30429737a8a567` |
| `~/minerl-diamond-project/datasets/bc_cache_staged/chop/diamond/segment_end.npy` | 0.2 MB | `4b63caf410378969b2663e650d54e1e3325758c5a2b6a1be231766d8f7ffe6ad` |
| `~/minerl-diamond-project/datasets/bc_cache_staged/chop/treechop/action.npy` | 3.4 MB | `9992195991090f84ca3455e642634a9cd7ee0268dca1c5f1251a4b6993a60669` |
| `~/minerl-diamond-project/datasets/bc_cache_staged/chop/treechop/info.json` | 0.0 MB | `1bee9570ef40c6c4e218339c5d3ed82cd9dca18688cd44b6e7913146a61dd8dc` |
| `~/minerl-diamond-project/datasets/bc_cache_staged/chop/treechop/reward.npy` | 1.7 MB | `84427177538610aef579356b3cb5adfc2923d8273cc10a787dc402ed118bd2a5` |
| `~/minerl-diamond-project/datasets/bc_cache_staged/chop/treechop/segment_end.npy` | 0.4 MB | `97fcde57f21acca6d7f5a936ab240c414974c61b0b35782fb11d3317c59b4d0c` |
| `~/minerl-diamond-project/datasets/bc_cache/ironpickaxe/pov.npy` | 5.14 GB | not computed (> 5 GB) |
| `~/minerl-diamond-project/datasets/bc_cache/treechop/pov.npy` | 5.19 GB | not computed (> 5 GB) |
| `~/minerl-diamond-project/datasets/bc_cache_staged/chop/treechop/pov.npy` | 5.19 GB | not computed (> 5 GB) |

### DQfD checkpoint bundles (`~/dqfd_work/*.tar`, own runs; `*_pretrained.tar` / `*_vm.tar` per config)

The DQfD tooling that wrote and evaluated these files is kept privately; the reports are in `dqfd/results_iron/report_*.md`.

Obtain from: TODO (Ryan fills link)

| path on build machine | size | sha256 |
|---|---|---|
| `~/dqfd_work/iron_c1_pretrained.tar` | 614.2 MB | `6899b3d6f0bccf822600b16abaff927f435e06cfa4249adab568e793d48c3dcb` |
| `~/dqfd_work/iron_c1_vm.tar` | 786.6 MB | `f4aa112ba7153aa2687ddccb85cfe51fc45cbec69dadbc75cac1371379cfe2fa` |
| `~/dqfd_work/iron_d1_pretrained.tar` | 845.0 MB | `e6c6be280f2e8ba0da269990ace1cb5675d25caf41d9f9902f3abc9ca1779850` |
| `~/dqfd_work/iron_d1_vm.tar` | 2.03 GB | `4c4ba6405d94acf1992ed4f300f9d004a9f1c7cbce1b9947c739f5210966f928` |
| `~/dqfd_work/iron_e1_pretrained.tar` | 614.8 MB | `f40df85d14797c0c4c4c3ebae11f6402a254a54fb3c2ec6cc960406ed40d9c52` |
| `~/dqfd_work/iron_e1_vm.tar` | 1.81 GB | `80d1ea4473256c188be50db0d782aa587c080783660696542ee7254b08555429` |
| `~/dqfd_work/iron_f1_pretrained.tar` | 1.19 GB | `dade7c2283ad58b63eb8af5d8c97a673437e2ff049e3b877263e2631e95f1bc6` |
| `~/dqfd_work/iron_f1_vm.tar` | 1.81 GB | `2e6c6b0d344983d4e359fdb23786101d7f94c76622e1a0e345eaa399eda6b970` |
| `~/dqfd_work/iron_g1_pretrained.tar` | 1.71 GB | `f16621169ecb8cd3c6b2104fde2b240ec653be6bb7c5c8674c23cd0ca6c3e6e2` |
| `~/dqfd_work/iron_g1_vm.tar` | 2.07 GB | `e4286357c486fc69f5eda152a0dd1585078ea3fe4be551f1005f225f8a707f1f` |
| `~/dqfd_work/iron_r1_pretrained.tar` | 845.0 MB | `928d0a9c49e408e6abd3fc4d61a8c6816530002139750369c7f7d8d368e47751` |
| `~/dqfd_work/iron_r1_vm.tar` | 2.03 GB | `fddb932c8eb1cca9b52e7341e349734e136bcfce04a14bad8398553573cdb542` |
| `~/dqfd_work/iron_vm.tar` | 0.7 MB | `ee96360d3a6fb7a4063d209a55c1a1f2c5ac65fca3e9495a92e25972f860abd5` |
| `~/dqfd_work/iron_vm_d.tar` | 0.8 MB | `c3543e65cfa7a5c9fe59afd7888ec2a98af3e15dd47e2b3d3757c4ec0cf155e4` |
| `~/dqfd_work/iron_vm_e.tar` | 0.9 MB | `b959ad909f181e3fd8f4d35cf1756c71190b1911c14c3168d508c30d5338dc2d` |
| `~/dqfd_work/iron_vm_f.tar` | 1.0 MB | `05c886d95e84e657c57668cd4050a64aaa160b7158819e591560a251a03409df` |
| `~/dqfd_work/iron_vm_g.tar` | 1.1 MB | `0b8acc87d5b7e688dc96efb584568865a3608e18f8fa1d6ac7443a7b98656de7` |
| `~/dqfd_work/iron_vm_r1.tar` | 0.8 MB | `e5d894e3382310def0e01d1e556423697416f1dfe347d734eaae0190789a1f87` |

### DQfD evaluated weights (`iron/runs/<run>/weights/`, pretrain_complete and final per run)

Obtain from: TODO (Ryan fills link)

| path on build machine | size | sha256 |
|---|---|---|
| `~/dqfd_work/iron/runs/iron_b1/weights/final_upd0012498_env01000000.pt` | 2.4 MB | `b8957c8a0f889b519b1778eb81fc95c70a19c196885ef2d68f572d7930e3baaa` |
| `~/dqfd_work/iron/runs/iron_b1/weights/pretrain_complete_upd0010000_env00000000.pt` | 2.4 MB | `ef55188d10fbaeea998f23dc325c8e85a26080d02ad3afea099ff3b902e57438` |
| `~/dqfd_work/iron/runs/iron_c1/weights/final_upd0259750_env01000000.pt` | 2.4 MB | `fe1d9f859a6cf8fe4b6eabbe4049c7202d7b5985e2a875a95b4b50cf86b9b544` |
| `~/dqfd_work/iron/runs/iron_c1/weights/pretrain_complete_upd0010000_env00000000.pt` | 2.4 MB | `8e3a8bd302f49f88258b2f7af949a2db72bb5abb8cc4deb81ce3253f903f242e` |
| `~/dqfd_work/iron/runs/iron_d1/weights/final_upd0449750_env01000000.pt` | 2.4 MB | `3224c46361cdb8105e909724fe98cb1b3603da4070d04e897938f92eec52b675` |
| `~/dqfd_work/iron/runs/iron_d1/weights/pretrain_complete_upd0200000_env00000000.pt` | 2.4 MB | `c0d0461c825add4ce43ab49083fc87d8248a166625ae1b4df99ef0cf454a17ec` |
| `~/dqfd_work/iron/runs/iron_e1/weights/final_upd0255750_env01000000.pt` | 2.4 MB | `adff45281e541a56007d3799da3a327d6774f80e5294ba2cb4c8767f13e034ab` |
| `~/dqfd_work/iron/runs/iron_e1/weights/pretrain_complete_upd0006000_env00000000.pt` | 2.4 MB | `e39ec65e03f87d0eeb9f3cf058455c4860cc9858c62fb11124fde4b2e1c5fef5` |
| `~/dqfd_work/iron/runs/iron_f1/weights/final_upd0255750_env01000000.pt` | 2.4 MB | `5164af7979d25a916078606977012b1cb809d9e89413ea64dff4ca37c8225ad3` |
| `~/dqfd_work/iron/runs/iron_f1/weights/pretrain_complete_upd0006000_env00000000.pt` | 2.4 MB | `f88f646ef16c7f77f69ad5da467da4aebb09103d157ce3c1762a2a3d81f19bcb` |
| `~/dqfd_work/iron/runs/iron_f_smoke/weights/final_upd0000000_env00000400.pt` | 2.4 MB | `b38ab07af05735740cf42db68150c2bee2b01dccbeeac24445dd35008caf4311` |
| `~/dqfd_work/iron/runs/iron_g1/weights/final_upd0261750_env01000000.pt` | 2.3 MB | `ec01a93bd4ca182614ed1c2f54f78051af12133a3f2210779a93e0c9412a648a` |
| `~/dqfd_work/iron/runs/iron_g1/weights/pretrain_complete_upd0012000_env00000000.pt` | 2.3 MB | `c9cf5c76d27bae6c6e9a0c7f1315db5f31e3d6f0503c48f01b990b3afcac1418` |
| `~/dqfd_work/iron/runs/iron_r1/weights/final_upd0449750_env01000000.pt` | 2.4 MB | `be57aeb7f6e7632ffe7fe657d30d5c73965e370792dd750491a17b88b2e9b200` |
| `~/dqfd_work/iron/runs/iron_r1/weights/pretrain_complete_upd0200000_env00000000.pt` | 2.4 MB | `4962ca979a9ada6fa568df9887e9983863e377b4c6451d09385cc924c1d06c36` |
| `~/dqfd_work/iron/runs/iron_smoke/weights/final_upd0000005_env00003000.pt` | 2.4 MB | `03d9d99fbb29533d142ef0771fea5f715dd6b7ed22e67f0e8c6888cb30dc0cb8` |
| `~/dqfd_work/iron/runs/iron_t1/weights/pretrain_complete_upd0010000_env00000000.pt` | 2.4 MB | `c1640f4f0e3302b5006abec3bb4978c299d4801749e39628221497d1b6b0a832` |

### DQfD expert cache and demo window index (`iron/cache/`)

Obtain from: TODO (Ryan fills link)

| path on build machine | size | sha256 |
|---|---|---|
| `~/dqfd_work/iron/cache/expert_cache.npz` | 136.3 MB | `718b35c228c92d4723e0706261d83c83078e134fd16664c574b3ee433854548f` |
| `~/dqfd_work/iron/cache/expert_cache_g.npz` | 220.2 MB | `aedba603ac7d341359805d202533822a92d42e19ed0aaa3b60e72aa1742a310f` |
| `~/dqfd_work/iron/cache/windows_N100.npz` | 0.2 MB | `13d5dba3089bb053166fa51fd97dfa18b7751355ebe342f35570af1a3abd69ab` |
| `~/dqfd_work/iron/cache/windows_N200_h7.npz` | 0.3 MB | `f26e9461b7fa1e80ca8434ec08340fcd00b61cc1b3553de3759bf2cc42a7556e` |

### Standalone PPO / BC experiments (`~/minerl-diamond-project/standalone/`; the fine-tune code snapshot is kept privately)

Obtain from: TODO (Ryan fills link)

| path on build machine | size | sha256 |
|---|---|---|
| `~/minerl-diamond-project/standalone/ppo_treechop_50k.zip` | 7.0 MB | `69c73b7afc3a3ec5709ba57c84663865da62455b5647db18d04ee666361e3525` |
| `~/minerl-diamond-project/standalone/ppo_treechop_finetune_100k.zip` | 7.0 MB | `2510c923005a269b4ac8874686fa284dcd91961853f8689939cd1076c4d993cf` |
| `~/minerl-diamond-project/standalone/ppo_treechop_finetune_10k_lr1e5.zip` | 7.0 MB | `d04d458ca30c90b81e8f22746a2a305d56d79b4bb6d756e71927fbc2b30ae30d` |
| `~/minerl-diamond-project/standalone/ppo_treechop_smoke_5000.zip` | 7.0 MB | `5e7d7675f927d452f630d626375787298235c82b9db1ad7f0c6297e5654cb547` |
| `~/minerl-diamond-project/standalone/bc_all_s0.pth` | 2.3 MB | `4af1b2977c16e1091ae7a10498c53696ef7ea7f0cf0c090792cc390cd0699d87` |

### Folders (no per-file hashes)

Obtain from: TODO (Ryan fills link)

| folder | size | files | what |
|---|---|---|---|
| `~/dqfd_work/agent/MineRLTreechop-v0` | 1.41 GB | 630 | agent data: the MineRLTreechop-v0 demonstrations next to the chop DQfD agent folder (teammate's `agent/`, not included in this repo) |
| `~/minerl-diamond-project/datasets/MineRLTreechop-v0` | 1.41 GB | 630 | MineRL 2021 demonstrations (`minerl.data.download`) |
| `~/minerl-diamond-project/datasets/MineRLObtainIronPickaxe-v0` | 2.61 GB | 1,404 | MineRL 2021 demonstrations |
| `~/minerl-diamond-project/datasets/MineRLObtainDiamond-v0` | 3.40 GB | 366 | MineRL 2021 demonstrations |
| `~/dqfd_work/iron/runs` | 22.19 GB | 450 | all DQfD run folders (every checkpoint, replay, logs); the evaluated weights are listed above |
