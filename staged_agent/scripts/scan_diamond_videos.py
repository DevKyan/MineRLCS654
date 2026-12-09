"""
Run the diamond-ore color test over recorded episode videos, to see how often it
fires on the agent's own view and whether diamond ore came into view unmined.

    python scripts/scan_diamond_videos.py --csv results/full210_v2.csv --videos videos/full210_v2
    python scripts/scan_diamond_videos.py --csv results/fd_smoke30.csv --videos videos/fd_smoke30

Scans each episode from the step it entered --stage (default find_diamond) to its
end; with find_diamond, frames of the dig down and of the bottom are counted apart
(the dig ends at the CSV's descent end step). Frame N of seed<N>.mp4 is step N.

The test (tuned on the frames before the 72 human diamonds in the find_diamond BC
cache): a pixel is "diamond-colored" if its hue is 140-195 degrees, saturation
>= 0.25 and chroma (max - min channel) >= 10; a frame fires with >= MIN_PIXELS
of them. "center" = the same within the middle 32x32 (what the crosshair is on).
The video is the 64x64 view enlarged 4x with a text label at the top: each 4x4
block is read back as the mean of its middle 2x2 pixels, and the top 5 rows
(the label) are left out.

Writes OUT.csv (one row per event: a run of firing frames, gaps of up to 2 steps
allowed) and OUT.png (per event, the frame with the most diamond-colored pixels,
next to it the same frame with those pixels in magenta; label = seed:step).
Prints totals per episode and overall. Reads only.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HUE = (140.0, 195.0)
MIN_SAT = 0.25
MIN_CHROMA = 10.0
MIN_PIXELS = 2
LABEL_ROWS = 5          # rows of the 64x64 view under the video's text label
GAP = 2                 # firing frames this close together are one event
MAX_TILES = 150


def diamond_mask(pov):
    """pov: (64, 64, 3) RGB uint8 -> bool mask of diamond-colored pixels."""
    f = pov.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx = f.max(-1)
    chroma = mx - f.min(-1)
    c = chroma + 1e-6
    hue = np.where(mx == r, ((g - b) / c) % 6, np.where(mx == g, (b - r) / c + 2, (r - g) / c + 4)) * 60
    sat = chroma / (mx + 1e-6)
    return (hue >= HUE[0]) & (hue <= HUE[1]) & (sat >= MIN_SAT) & (chroma >= MIN_CHROMA)


def video_frame_to_pov(bgr):
    """A 256x256 BGR video frame -> the 64x64 RGB view (middle 2x2 of each 4x4 block)."""
    rgb = bgr[:, :, ::-1].astype(np.float32)
    blocks = rgb.reshape(64, 4, 64, 4, 3)[:, 1:3, :, 1:3, :]
    return blocks.mean(axis=(1, 3)).round().astype(np.uint8)


def scan_episode(path, start, split):
    """Yields (step, pov, n_pixels, n_center) for frames from step `start` on."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    step = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if step >= start:
            pov = video_frame_to_pov(frame)
            m = diamond_mask(pov)
            m[:LABEL_ROWS] = False
            yield step, pov, int(m.sum()), int(m[16:48, 16:48].sum()), m
        step += 1
    cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--csv", required=True)
    p.add_argument("--videos", required=True)
    p.add_argument("--stage", default="find_diamond")
    p.add_argument("--out", default=None, help="output prefix (default: diamond_scan_<videos folder name>)")
    args = p.parse_args()

    out = Path(args.out or "diamond_scan_{}".format(Path(args.videos).name))
    rows = list(csv.DictReader(open(args.csv)))
    episodes = []
    for r in rows:
        entered = json.loads(r["stage_entered_at"])
        if args.stage not in entered:
            continue
        descent = json.loads(r["descent"]) if r.get("descent") else []
        split = descent[0][1] if (args.stage == "find_diamond" and descent) else None
        episodes.append((int(r["seed"]), entered[args.stage], split))

    print("{} episodes reached {}".format(len(episodes), args.stage))
    events, tiles = [], []
    totals = {"down": [0, 0], "bottom": [0, 0], "all": [0, 0]}   # [frames, firing frames]

    for seed, start, split in episodes:
        path = Path(args.videos) / "seed{}.mp4".format(seed)
        if not path.exists():
            print("  seed {}: no video at {}".format(seed, path))
            continue
        fired, current = 0, None
        n = 0
        for step, pov, n_px, n_center, m in scan_episode(path, start, split):
            n += 1
            part = "all" if split is None else ("down" if step < split else "bottom")
            totals[part][0] += 1
            if n_px < MIN_PIXELS:
                continue
            fired += 1
            totals[part][1] += 1
            if current and step - current["end"] <= GAP + 1:
                current["end"] = step
                current["frames"] += 1
                current["center_frames"] += n_center >= MIN_PIXELS
                if n_px > current["max_pixels"]:
                    current.update(max_pixels=n_px, best_step=step, best=(pov, m))
            else:
                current = dict(seed=seed, part=part, start=step, end=step, frames=1,
                               center_frames=int(n_center >= MIN_PIXELS), max_pixels=n_px,
                               best_step=step, best=(pov, m))
                events.append(current)
        print("  seed {}: {} frames from step {}, {} firing ({:.2%})".format(
            seed, n, start, fired, fired / max(n, 1)))

    for part, (n, f) in totals.items():
        if n:
            print("{}: {} frames, {} firing ({:.2%})".format(part, n, f, f / n))
    long_events = [e for e in events if e["frames"] >= 3]
    print("{} events (runs of firing frames); {} lasting 3+ frames; {} with the center firing".format(
        len(events), len(long_events), sum(e["center_frames"] > 0 for e in events)))

    with open(str(out) + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "part", "start_step", "end_step", "frames", "center_frames", "max_pixels", "best_step"])
        for e in events:
            w.writerow([e["seed"], e["part"], e["start"], e["end"], e["frames"], e["center_frames"],
                        e["max_pixels"], e["best_step"]])
    print("wrote {}.csv".format(out))

    if events:
        import cv2
        shown = sorted(events, key=lambda e: (-e["frames"], -e["max_pixels"]))[:MAX_TILES]
        tiles = []
        for e in shown:
            pov, m = e["best"]
            big = pov.repeat(3, 0).repeat(3, 1).copy()
            marked = pov.copy()
            marked[m] = (255, 0, 255)
            pair = np.concatenate([big, marked.repeat(3, 0).repeat(3, 1)], axis=1)
            bgr = np.ascontiguousarray(pair[:, :, ::-1])
            text = "{}:{} x{}".format(e["seed"], e["best_step"], e["frames"])
            for color, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(bgr, text, (3, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, th)
            tiles.append(bgr)
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.concatenate([np.concatenate(tiles[i:i + cols], axis=1) for i in range(0, len(tiles), cols)], axis=0)
        cv2.imwrite(str(out) + ".png", sheet)
        print("wrote {}.png: {} events, longest first (seed:step xframes)".format(out, len(shown)))


if __name__ == "__main__":
    main()
