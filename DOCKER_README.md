# Run MineRL Treechop DQfD with Docker

This guide covers building the image, checking the environment, and running the agent. See [DQfD_README.md](DQfD_README.md) for the training pipeline, losses, and hyperparameters.

## Project layout

Keep the following paths relative to the new project root. These commands use the `Tree_Chop/` layout from the agent README.

```text
dqfd-treechop/
├── Dockerfile
├── requirements-py39-working.txt
├── vendor/
│   └── minerl-0.4.4/            # Patched MineRL source
└── Agent/
    ├── DQfD_agent.py
    ├── action_maps.py
    ├── dqn_model.py
    ├── test.py
    ├── validate_agent.py
    ├── ...                     # Other Treechop modules
    └── MineRLTreechop-v0/       # Extracted expert trajectories
```

Keep the extracted dataset next to `DQfD_agent.py`. If you put the scripts directly in the project root, put the dataset there too and remove the `Tree_Chop/` prefix from the commands and run paths below.

## Build and open the container

Run these commands from the project root on a machine with Docker. GPU training also requires a working NVIDIA driver and GPU access through Docker.

```bash
docker build --progress=plain -t minerl-dqfd:0.4.4 .
docker run --rm -it --gpus all \
  --mount "type=bind,source=$PWD,target=/workspace" \
  minerl-dqfd:0.4.4
```

The Dockerfile packages Python 3.9.23, JDK 8, Xvfb, the pinned Python dependencies, and the patched MineRL source. The source mount makes your scripts and expert recordings available under `/workspace`. Output written there is saved on the host even after the container exits. For a CPU-only validation session, omit `--gpus all`.

## Check CUDA, expert data, and Minecraft

Run these commands **inside the container**, from `/workspace`.

```bash
python -c 'import torch; x = torch.ones(1, device="cuda", requires_grad=True); x.square().sum().backward(); print(torch.__version__, torch.cuda.get_device_name(0))'
python Tree_Chop/validate_agent.py --real-data 3
```

The CUDA command checks that PyTorch can run a backward pass on the GPU. The validation script checks the agent and three expert recordings without launching Minecraft. Skip the CUDA command in a CPU-only session.

Before a long training run, check that MineRL can start and step a headless game:

```bash
xvfb-run -a python - <<'PY'
import gym
import minerl

env = gym.make("MineRLTreechop-v0")
try:
    print("Reset POV:", env.reset()["pov"].shape)
    obs, reward, done, info = env.step(env.action_space.noop())
    print("Step POV:", obs["pov"].shape)
finally:
    env.close()
PY
```

This checks the stock Treechop environment. Your training entry point performs its own environment setup.

## Train, resume, and evaluate

Run each command from `/workspace` inside the container. Xvfb supplies the virtual display for Minecraft.

```bash
# Start expert pretraining, then online training
xvfb-run -a python Tree_Chop/test.py --run_name t1

# Resume from the latest full checkpoint in this run
xvfb-run -a python Tree_Chop/test.py --resume Tree_Chop/runs/t1

# Evaluate the latest saved weights for five episodes
xvfb-run -a python Tree_Chop/test.py --test_dqn \
  --weights Tree_Chop/runs/t1/weights/latest.pt --episodes 5
```

Each run writes to `Tree_Chop/runs/<name>/`, which holds `checkpoints/`, `weights/`, and `training_log.jsonl`. Use a new run name for each fresh experiment. Keep the full checkpoint directory to resume training and the weights file to evaluate a trained model.

## Troubleshooting

- **Docker cannot find the requirements file or patched source.** Run the build from the directory containing `Dockerfile` and verify the paths in the layout above.
- **Pip reports a missing local file.** Check `requirements-py39-working.txt` for additional desktop-only paths with `grep -nE 'file:|^(-e|--editable)[[:space:]]' requirements-py39-working.txt`. The Dockerfile already filters out the MineRL entry and installs the vendored copy.
- **The dataset cannot be opened.** Verify that the extracted trajectory directories are under `Tree_Chop/MineRLTreechop-v0/` and that the folder name matches `CHALLENGE_NAME`.
- **Docker cannot allocate a GPU.** Verify GPU access on the host and through Docker before debugging the DQfD code.
- **Validation passes but Minecraft fails.** Check the output of the headless smoke test. The validation script only exercises the agent and recorded data.
