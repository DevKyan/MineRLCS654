# Run MineRL Treechop DQfD with Docker

DQfD (Deep Q-learning from Demonstrations) on `MineRLTreechop-v0`, the code behind the report section
*DQfD Training and Experiments*. It is separate from the staged agent in `../staged_agent/`. This guide
covers building the image, checking the environment, and running the agent.

[← Back to README](../README.md)

## Project layout

Paths are relative to the repository root; the agent code lives in `dqfd_treechop/agent/`.

```text
<repo root>/
├── requirements-py39-working.txt
├── vendor/                      # Not tracked in git; provide locally
│   ├── minerl-0.4.4/            # Patched MineRL source
│   └── MixinGradle-dcfaf61/
└── dqfd_treechop/
    ├── Dockerfile.dqfd
    └── agent/
        ├── DQfD_agent.py
        ├── action_maps.py
        ├── dqn_model.py
        ├── test.py
        ├── validate_agent.py
        ├── ...                 # Other Treechop modules
        └── MineRLTreechop-v0/   # Extracted expert trajectories (not tracked in git)
```

Keep the extracted dataset next to `DQfD_agent.py`, in `dqfd_treechop/agent/MineRLTreechop-v0/`.

## Build and open the container

Run these commands from the project root on a machine with Docker. GPU training also requires a working NVIDIA driver and GPU access through Docker.

```bash
docker build --progress=plain -f dqfd_treechop/Dockerfile.dqfd -t minerl-dqfd:0.4.4 .
docker run --rm -it --gpus all \
  --mount "type=bind,source=$PWD,target=/workspace" \
  minerl-dqfd:0.4.4
```

`Dockerfile.dqfd` packages Python 3.9.23, JDK 8, Xvfb, the pinned Python dependencies, and the patched MineRL source. The source mount makes your scripts and expert recordings available under `/workspace`. Output written there is saved on the host even after the container exits. For a CPU-only validation session, omit `--gpus all`.

## Check CUDA, expert data, and Minecraft

Run these commands **inside the container**, from `/workspace`.

```bash
python -c 'import torch; x = torch.ones(1, device="cuda", requires_grad=True); x.square().sum().backward(); print(torch.__version__, torch.cuda.get_device_name(0))'
python dqfd_treechop/agent/validate_agent.py --real-data 3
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
xvfb-run -a python dqfd_treechop/agent/test.py --run_name t1

# Resume from the latest full checkpoint in this run
xvfb-run -a python dqfd_treechop/agent/test.py --resume dqfd_treechop/agent/runs/t1

# Evaluate the latest saved weights for five episodes
xvfb-run -a python dqfd_treechop/agent/test.py --test_dqn \
  --weights dqfd_treechop/agent/runs/t1/weights/latest.pt --episodes 5
```

Each run writes to `dqfd_treechop/agent/runs/<name>/`, which holds `checkpoints/`, `weights/`, and `training_log.jsonl`. Use a new run name for each fresh experiment. Keep the full checkpoint directory to resume training and the weights file to evaluate a trained model.

## Troubleshooting

- **Docker cannot find the requirements file or patched source.** Run the build from the repository root with `-f dqfd_treechop/Dockerfile.dqfd` and verify the paths in the layout above.
- **Pip reports a missing local file.** Check `requirements-py39-working.txt` for additional desktop-only paths with `grep -nE 'file:|^(-e|--editable)[[:space:]]' requirements-py39-working.txt`. `Dockerfile.dqfd` already filters out the MineRL entry and installs the vendored copy.
- **The dataset cannot be opened.** Verify that the extracted trajectory directories are under `dqfd_treechop/agent/MineRLTreechop-v0/` and that the folder name matches `CHALLENGE_NAME`.
- **Docker cannot allocate a GPU.** Verify GPU access on the host and through Docker before debugging the DQfD code.
- **Validation passes but Minecraft fails.** Check the output of the headless smoke test. The validation script only exercises the agent and recorded data.
