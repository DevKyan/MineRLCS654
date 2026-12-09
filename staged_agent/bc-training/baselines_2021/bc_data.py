import argparse
import copy
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from common import DATA_DIR, dataset_action_batch_to_actions
from segments import SOURCES_FOR_STAGE, STAGES, segment_bounds, steps_to_next_gain

# BC_CACHE points training at a copy elsewhere, e.g. on a faster local disk
CACHE_DIR = Path(os.environ.get("BC_CACHE", DATA_DIR / "bc_cache"))
SOURCES = {
    "treechop": "MineRLTreechop-v0",
    "diamond": "MineRLObtainDiamond-v0",
    "ironpickaxe": "MineRLObtainIronPickaxe-v0",
}
ACTION_KEYS = ["attack", "camera", "forward", "jump"]  # what dataset_action_batch_to_actions reads
LABELS = "per-frame"  # label rule recorded in each cache's info.json (a turn only if >5 degrees in that frame)


def trajectory_dirs(source):
    root = DATA_DIR / SOURCES[source]
    if not root.is_dir():
        raise SystemExit(f"No {root}")
    return sorted(p for p in root.iterdir() if (p / "rendered.npz").exists())


def print_stats(source, stage):
    kept, lengths, logs = [], [], []
    for d in trajectory_dirs(source):
        r = np.load(d / "rendered.npz")
        lengths.append(len(r["reward"]))
        bounds = segment_bounds(r, stage)
        if bounds is None:
            continue
        start, end = bounds
        kept.append(end - start)
        if stage == "chop" and "observation$inventory$log" in r:
            logs.append(int(r["observation$inventory$log"][start:end].max(initial=0)))
    total = int(np.sum(lengths))
    if not kept:
        print(f"{stage}/{source}: 0 of {len(lengths)} demos have a {stage} segment")
        return
    kept = np.array(kept)
    print(f"{stage}/{source}: {len(kept)} of {len(lengths)} demos have a {stage} segment; keeping "
          f"{kept.sum():,} of {total:,} frames ({kept.sum() / total:.0%}); "
          f"frames per segment: median {int(np.median(kept))}")
    if logs:
        print(f"  most logs held during the chop segment: median {int(np.median(logs))}")


def build(source, stage):
    import minerl  # slow import; only needed here

    out = CACHE_DIR / stage / source
    if (out / "info.json").exists():
        print(f"{stage}/{source}: already cached in {out}")
        return
    dirs = trajectory_dirs(source)
    bounds = {d.name: segment_bounds(np.load(d / "rendered.npz"), stage) for d in dirs}
    bounds = {name: b for name, b in bounds.items() if b is not None}
    demo_dirs = {d.name: d for d in dirs}
    capacity = sum(end - start for start, end in bounds.values())
    if capacity == 0:
        raise SystemExit(f"{stage}/{source}: no demo has a {stage} segment")

    tmp = CACHE_DIR / f".{stage}-{source}-partial"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    pov = np.lib.format.open_memmap(tmp / "pov.npy", mode="w+", dtype=np.uint8, shape=(capacity, 64, 64, 3))
    action = np.full(capacity, -1, dtype=np.int64)
    reward = np.zeros(capacity, dtype=np.float32)
    segment_end = np.zeros(capacity, dtype=bool)
    raw_camera = np.zeros((capacity, 2), dtype=np.float32)      # pitch, yaw change per frame
    raw_keys = np.zeros((capacity, 3), dtype=np.int8)           # forward, jump, attack
    steps_to_gain = np.full(capacity, -1, dtype=np.int64)       # steps until the next log / ore / diamond

    # load_data reads one demo in order; it checks every dataset folder in
    # data_dir, so don't leave half-downloaded zips in data/ while this runs.
    data = minerl.data.make(SOURCES[source], data_dir=str(DATA_DIR), num_workers=1)
    n, skipped, t0 = 0, 0, time.time()
    for name in tqdm(data.get_trajectory_names(), desc=f"{stage}/{source}"):
        start, end = bounds.get(name, (0, 0))
        if end - start < 2:
            skipped += 1
            continue
        frames, acts, rews = [], {k: [] for k in ACTION_KEYS}, []
        for i, (obs, act, rew, _, _) in enumerate(data.load_data(name)):
            if i >= end:
                break
            if i < start:
                continue
            frames.append(obs["pov"])
            for k in ACTION_KEYS:
                acts[k].append(act[k])
            rews.append(rew)
        t = len(frames)
        if t < 2:
            skipped += 1
            continue
        pov[n:n + t] = np.stack(frames)
        batch = {k: np.array(v) for k, v in acts.items()}
        action[n:n + t] = dataset_action_batch_to_actions(batch, accumulate_turns=False)
        raw_camera[n:n + t] = np.asarray(batch["camera"], dtype=np.float32).reshape(t, 2)
        for column, key in enumerate(("forward", "jump", "attack")):
            raw_keys[n:n + t, column] = np.asarray(batch[key]).reshape(t)
        rendered = np.load(demo_dirs[name] / "rendered.npz")
        steps_to_gain[n:n + t] = steps_to_next_gain(rendered, stage, start, t)
        reward[n:n + t] = rews
        segment_end[n + t - 1] = True
        n += t
    pov.flush()
    del pov

    np.save(tmp / "action.npy", action[:n])
    np.save(tmp / "reward.npy", reward[:n])
    np.save(tmp / "segment_end.npy", segment_end[:n])
    np.save(tmp / "raw_camera.npy", raw_camera[:n])
    np.save(tmp / "raw_keys.npy", raw_keys[:n])
    np.save(tmp / "steps_to_gain.npy", steps_to_gain[:n])
    info = {"source": SOURCES[source], "stage": stage, "frames": n,
            "valid_frames": int((action[:n] != -1).sum()),
            "demos": int(segment_end[:n].sum()), "skipped_demos": skipped, "labels": LABELS}
    with open(tmp / "info.json", "w") as f:
        json.dump(info, f, indent=2)
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp.rename(out)
    print(f"{stage}/{source}: {info['demos']} demos, {n:,} frames ({info['valid_frames']:,} with an action), "
          f"{time.time() - t0:.0f}s -> {out}")


class DemoFrames:
    """(frame, action) pairs with a valid action, from one or more cached sources.

    Frames stay memory-mapped on disk and are read a chunk of whole demos at a
    time (chunks + load_chunk). Reading random single frames is fine while the
    cache fits in the file cache, but slows to a crawl once it doesn't (all
    three sources are ~13 GB; the cluster pod has 8 GB).
    """

    def __init__(self, sources, stage="chop"):
        self.povs, self.rows, self.gains = [], [], []
        self.demos = []  # (source index, first frame, end frame, labelled frames)
        for s, source in enumerate(sources):
            d = CACHE_DIR / stage / source
            if not (d / "info.json").exists():
                raise SystemExit(f"No cache for {stage}/{source}; run: "
                                 f"python baselines_2021/bc_data.py --stage {stage} {source}")
            if json.loads((d / "info.json").read_text()).get("labels") != LABELS:
                print(f"WARNING: {stage}/{source} was built with another label rule; rebuild it: delete "
                      f"{d} and run: python baselines_2021/bc_data.py --stage {stage} {source}")
            gain_path = d / "steps_to_gain.npy"
            self.gains.append(np.load(gain_path) if gain_path.exists() else None)
            n = json.loads((d / "info.json").read_text())["frames"]
            self.povs.append(np.load(d / "pov.npy", mmap_mode="r")[:n])
            action = np.load(d / "action.npy")
            rows = np.flatnonzero(action != -1)
            self.rows.append((rows, action))
            ends = np.flatnonzero(np.load(d / "segment_end.npy")) + 1
            for start, end in zip(np.r_[0, ends[:-1]], ends):
                labelled = np.searchsorted(rows, end) - np.searchsorted(rows, start)
                self.demos.append((s, int(start), int(end), int(labelled)))
        self.sizes = {s: len(rows) for s, (rows, _) in zip(sources, self.rows)}

    def __len__(self):
        return sum(d[3] for d in self.demos)

    def split(self, fraction, seed):
        """Hold out whole demos for validation (not single frames: neighbouring frames
        are near-copies, so a frame-level split would leak into validation).
        Returns (train, validation) views that share the cached arrays."""
        order = np.random.default_rng(seed).permutation(len(self.demos))
        n_val = max(1, int(round(fraction * len(self.demos)))) if fraction > 0 else 0
        if n_val >= len(self.demos):
            raise SystemExit(f"Only {len(self.demos)} demos: too few for a validation split")
        return self._subset(order[n_val:]), self._subset(order[:n_val])

    def _subset(self, indices):
        view = copy.copy(self)
        view.demos = [self.demos[i] for i in sorted(indices)]
        return view

    def labels(self):
        """Action label of every labelled frame in these demos (cheap: actions are in RAM)."""
        out = []
        for s, start, end, _ in self.demos:
            rows, action = self.rows[s]
            out.append(action[rows[np.searchsorted(rows, start):np.searchsorted(rows, end)]])
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)

    def chunks(self, rng, max_frames):
        """Shuffle the demos and group them into chunks of at most max_frames labelled
        frames (a longer demo gets a chunk of its own). Returns lists of demo indices."""
        groups, group, size = [], [], 0
        for i in rng.permutation(len(self.demos)):
            labelled = self.demos[i][3]
            if group and size + labelled > max_frames:
                groups.append(group)
                group, size = [], 0
            group.append(i)
            size += labelled
        if group:
            groups.append(group)
        return groups

    def chunk_size(self, group):
        return sum(self.demos[i][3] for i in group)

    def load_chunk(self, group, with_gain=False):
        """Labelled frames (N, 64, 64, 3) and actions (N,) of these demos, read into RAM.
        With with_gain=True, also steps until the human's next gain (-1: none; also -1
        for caches built before this was stored)."""
        povs = np.empty((self.chunk_size(group), 64, 64, 3), dtype=np.uint8)
        actions = np.empty(len(povs), dtype=np.int64)
        gains = np.full(len(povs), -1, dtype=np.int64)
        n = 0
        for i in sorted(group):  # file order: sequential reads
            s, start, end, labelled = self.demos[i]
            rows, action = self.rows[s]
            r = rows[np.searchsorted(rows, start):np.searchsorted(rows, end)]
            povs[n:n + labelled] = self.povs[s][start:end][r - start]
            actions[n:n + labelled] = action[r]
            if self.gains[s] is not None:
                gains[n:n + labelled] = self.gains[s][r]
            n += labelled
        if with_gain:
            return povs, actions, gains
        return povs, actions

    def load_chunk_frames(self, group):
        """All frames of these demos (labelled or not) in one block (M, 64, 64, 3), plus for
        each labelled frame: its position in the block, the block position of its demo's
        first frame, its action and steps to the next gain. Frame stacks are then built
        batch by batch (segments.gather_stack) instead of storing every stack."""
        total = sum(self.demos[i][2] - self.demos[i][1] for i in group)
        block = np.empty((total, 64, 64, 3), dtype=np.uint8)
        labelled_total = self.chunk_size(group)
        positions = np.empty(labelled_total, dtype=np.int64)
        starts = np.empty(labelled_total, dtype=np.int64)
        actions = np.empty(labelled_total, dtype=np.int64)
        gains = np.full(labelled_total, -1, dtype=np.int64)
        b, n = 0, 0
        for i in sorted(group):  # file order: sequential reads
            s, start, end, labelled = self.demos[i]
            rows, action = self.rows[s]
            r = rows[np.searchsorted(rows, start):np.searchsorted(rows, end)]
            block[b:b + end - start] = self.povs[s][start:end]
            positions[n:n + labelled] = b + (r - start)
            starts[n:n + labelled] = b
            actions[n:n + labelled] = action[r]
            if self.gains[s] is not None:
                gains[n:n + labelled] = self.gains[s][r]
            b += end - start
            n += labelled
        return block, positions, starts, actions, gains


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", choices=list(SOURCES))
    parser.add_argument("--stage", default="chop", choices=STAGES, help="which learned stage to cut out")
    parser.add_argument("--stats", action="store_true", help="print how much each source keeps, cache nothing")
    args = parser.parse_args()
    for source in args.sources:
        if source not in SOURCES_FOR_STAGE[args.stage]:
            print(f"{source} has no {args.stage} frames; skipping")
            continue
        if args.stats:
            print_stats(source, args.stage)
        else:
            build(source, args.stage)


if __name__ == "__main__":
    main()
