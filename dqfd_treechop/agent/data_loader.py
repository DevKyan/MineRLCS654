
from pathlib import Path

import minerl
from minerl.data import BufferedBatchIter

import numpy as np

data_path = Path(__file__).resolve().parent / "MineRLTreechop-v0"
trajectory_files = sorted(data_path.rglob("rendered.npz"))

if not trajectory_files:
    raise FileNotFoundError(f"No rendered.npz files found under {data_path.resolve()}")

lengths = []
for path in trajectory_files:
    with np.load(path) as trajectory:
        lengths.append(len(trajectory["reward"]))

print(f"Trajectories: {len(lengths):,}")
print(f"Total recorded transitions: {sum(lengths):,}")
print(f"Shortest trajectory: {min(lengths):,} transitions")
print(f"Longest trajectory: {max(lengths):,} transitions")


data = minerl.data.make(
    environment=data_path.name,
    data_dir=str(data_path.resolve().parent),
)

iterator = BufferedBatchIter(data)

for current_state, action, reward, next_state, done in iterator.buffered_batch_iter(
    batch_size=1,
    num_epochs=1,
):
    print("\nFirst BufferedBatchIter yield")
    print("Current POV:", np.shape(current_state["pov"]))
    print("Next POV:   ", np.shape(next_state["pov"]))
    print("Reward:     ", np.shape(reward))
    print("Done:       ", np.shape(done))

    for name, values in action.items():
        print(f"Action {name:>8}: {np.shape(values)}")

    break
else:
    print("The iterator did not yield any data.")