import argparse
import json

import numpy as np
import torch as th
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from bc_data import DemoFrames
from common import N_ACTIONS, OUTPUTS, NatureCNN, pick_device, pov_to_tensor
from segments import SOURCES_FOR_STAGE, STAGES, gather_stack

ACTION_NAMES = ["attack", "forward", "fwd+jump", "cam up", "cam down", "cam right", "cam left"]


def resolve_sources(value, stage):
    """'all' or a comma list; by default treechop for chop and every valid source otherwise."""
    allowed = SOURCES_FOR_STAGE[stage]
    if value is None:
        value = "treechop" if stage == "chop" else "all"
    sources = list(allowed) if value == "all" else value.split(",")
    for s in sources:
        if s not in allowed:
            raise SystemExit(f"'{s}' has no {stage} frames (use {', '.join(allowed)} or all)")
    return sources


def label_entropy(labels):
    """Cross-entropy of always predicting the label frequencies: the loss a network
    gets without looking at the image. Validation loss has to end below this."""
    freq = np.bincount(labels, minlength=N_ACTIONS) / max(len(labels), 1)
    nonzero = freq[freq > 0]
    return float(-(nonzero * np.log(nonzero)).sum()), freq


def augment_colors(x, gray_prob=0.2):
    """Randomly recolor a training batch (x: B x 3 x H x W, values in [0, 1]) so the network
    has to recognize logs by texture and shape instead of one species' colors: each image
    gets a brightness factor x0.6-1.4 and a gain x0.75-1.25 on each color channel (enough to
    turn oak-brown bark acacia-gray or dark-oak dark, not enough to turn leaves bark-brown),
    and gray_prob of the images become grayscale."""
    n = x.shape[0]
    brightness = th.empty(n, 1, 1, 1, device=x.device).uniform_(0.6, 1.4)
    gains = th.empty(n, 3, 1, 1, device=x.device).uniform_(0.75, 1.25)
    x = x * brightness * gains
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)
    to_gray = th.rand(n, 1, 1, 1, device=x.device) < gray_prob
    return th.where(to_gray, gray, x).clamp(0.0, 1.0)


def evaluate(network, frames, device, loss_function, approach_steps=40, approach_min=0,
             batch_size=256, chunk_frames=200_000, n_frames=1):
    """Mean loss, accuracy, accuracy per action, and "approach accuracy" on held-out demos.

    Approach accuracy is the accuracy on frames within approach_steps before the human
    gains the stage's target (a log, iron ore, the diamond): the frames where their
    moves point at the target. Returns it with the number of such frames (0 if none)."""
    network.eval()
    total_loss, n = 0.0, 0
    correct, seen = np.zeros(N_ACTIONS), np.zeros(N_ACTIONS)
    approach_correct, approach_n = 0, 0
    with th.no_grad():
        for group in frames.chunks(np.random.default_rng(0), chunk_frames if n_frames == 1 else chunk_frames // 2):
            if n_frames == 1:
                povs, actions, gains = frames.load_chunk(group, with_gain=True)
            else:
                block, positions, starts, actions, gains = frames.load_chunk_frames(group)
            for start in range(0, len(actions), batch_size):
                y = actions[start:start + batch_size]
                g = gains[start:start + batch_size]
                if n_frames == 1:
                    images = povs[start:start + batch_size]
                else:
                    images = gather_stack(block, positions[start:start + batch_size],
                                          starts[start:start + batch_size], n_frames)
                logits = network(pov_to_tensor(images, device))
                total_loss += loss_function(logits, th.from_numpy(y).to(device)).item() * len(y)
                predicted = logits.argmax(1).cpu().numpy()
                n += len(y)
                seen += np.bincount(y, minlength=N_ACTIONS)
                correct += np.bincount(y[predicted == y], minlength=N_ACTIONS)
                near = (g >= max(approach_min, 0)) & (g <= approach_steps)
                approach_n += int(near.sum())
                approach_correct += int((predicted[near] == y[near]).sum())
    network.train()
    per_action = np.where(seen > 0, correct / np.maximum(seen, 1), np.nan)
    approach_acc = approach_correct / approach_n if approach_n else float("nan")
    return total_loss / max(n, 1), correct.sum() / max(n, 1), per_action, approach_acc, approach_n


def evaluate_saved_model(args, sources, device):
    """--evaluate: score a saved model on this stage's validation demos, without training."""
    _, val_frames = DemoFrames(sources, args.stage).split(args.val_fraction, args.seed)
    state = load_checkpoint(args.evaluate, device)
    n_frames = state["cnn.0.weight"].shape[1] // 3     # 3 color channels per stacked frame
    network = NatureCNN((3 * n_frames, 64, 64), N_ACTIONS).to(device)
    network.load_state_dict(state)
    print(f"{args.evaluate}: stack of {n_frames} frame(s)")
    val_loss, val_acc, per_action, approach_acc, approach_n = evaluate(
        network, val_frames, device, nn.CrossEntropyLoss(), args.approach_steps, args.approach_min,
        n_frames=n_frames)
    print(f"{args.evaluate} on {args.stage} validation demos ({len(val_frames):,} frames, "
          f"{len(val_frames.demos)} demos):")
    print(f"  validation loss {val_loss:.3f}, accuracy {val_acc:.1%}")
    print(f"  approach accuracy {approach_acc:.1%} on {approach_n:,} frames "
          f"{args.approach_min}-{args.approach_steps} steps before a gain")
    print("  per action accuracy: " + ", ".join(
        f"{name} {acc:.0%}" for name, acc in zip(ACTION_NAMES, per_action)))


def load_checkpoint(path, device):
    """weights_only=True (safer) needs torch >= 1.13; older torch loads the normal way."""
    try:
        return th.load(path, map_location=device, weights_only=True)
    except TypeError:
        return th.load(path, map_location=device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="bc", help="results go to outputs/bc/<stage>/<name>")
    parser.add_argument("--stage", default="chop", choices=STAGES, help="which learned stage to train")
    parser.add_argument("--data", default=None,
                        help="comma-separated sources or 'all' (default: treechop for chop, all otherwise)")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="share of demos held out for validation")
    parser.add_argument("--stack", type=int, default=1,
                        help="frames per input: the current one plus frames 4, 8, ... steps earlier (default 1)")
    parser.add_argument("--augment", action="store_true",
                        help="randomly recolor training images (brightness, color gains, some grayscale)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-updates", type=int, default=None,
                        help="stop after this many gradient steps, to match another run's training "
                             "(every run prints its final update count)")
    parser.add_argument("--chunk-frames", type=int, default=200_000,
                        help="frames held in RAM at once (12 KB each); each epoch shuffles the demos, "
                             "splits them into chunks of this size and shuffles the frames within a chunk")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--approach-steps", type=int, default=40,
                        help="frames this many steps or fewer before the human gains the stage's target "
                             "(log, iron ore, diamond) count as 'approach' frames")
    parser.add_argument("--approach-min", type=int, default=0,
                        help="approach frames start this many steps before the gain (e.g. 60 for chop, "
                             "to skip the ~60 steps of chopping a log by hand)")
    parser.add_argument("--approach-weight", type=float, default=1.0,
                        help="loss weight of approach frames (1 = no weighting; e.g. 5 to emphasise them)")
    parser.add_argument("--evaluate", metavar="MODEL.pth",
                        help="only score this saved model on the validation demos, then exit")
    args = parser.parse_args()
    sources = resolve_sources(args.data, args.stage)

    if args.evaluate:
        evaluate_saved_model(args, sources, pick_device(args.device))
        return

    out_dir = OUTPUTS / "bc" / args.stage / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "checkpoint.pt"
    device = pick_device(args.device)
    th.manual_seed(args.seed)

    if args.stack > 1 and args.augment:
        raise SystemExit("--augment works on 3-channel images only; leave it off with --stack")
    network = NatureCNN((3 * args.stack, 64, 64), N_ACTIONS).to(device)
    optimizer = th.optim.Adam(network.parameters(), lr=args.lr)
    loss_function = nn.CrossEntropyLoss()                         # validation: plain mean
    train_loss_function = nn.CrossEntropyLoss(reduction="none")   # training: per frame, then weighted
    start_epoch, iter_count = 0, 0
    if checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path, device)
        if checkpoint.get("sources") != sources or checkpoint.get("stage") != args.stage:
            raise SystemExit(f"{checkpoint_path} was trained on {checkpoint.get('stage')}/{checkpoint.get('sources')}, "
                             f"not {args.stage}/{sources}; use another --name")
        network.load_state_dict(checkpoint["network"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch, iter_count = checkpoint["epoch"], checkpoint["iter_count"]
        print(f"Resuming from {checkpoint_path} after epoch {start_epoch}")
    best_val, best_epoch = float("inf"), None      # model.pth keeps the epoch with the lowest validation loss
    metrics_path = out_dir / "metrics.jsonl"
    if start_epoch and metrics_path.exists():       # resuming: carry over the best epoch so far
        rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
        if rows:
            best = min(rows, key=lambda m: m["val_loss"])
            best_val, best_epoch = best["val_loss"], best["epoch"]

    def finished():
        return args.max_updates is not None and iter_count >= args.max_updates

    if start_epoch >= args.epochs or finished():
        print(f"Already trained; final model at {out_dir / 'model.pth'}")
        return

    frames, val_frames = DemoFrames(sources, args.stage).split(args.val_fraction, args.seed)
    baseline, freq = label_entropy(frames.labels())
    with open(out_dir / "config.json", "w") as f:
        json.dump({**vars(args), "sources": sources,
                   "train_frames": len(frames), "train_demos": len(frames.demos),
                   "val_frames": len(val_frames), "val_demos": len(val_frames.demos),
                   "label_entropy": baseline,
                   "label_share": dict(zip(ACTION_NAMES, freq.round(4).tolist()))}, f, indent=2)
    writer = SummaryWriter(str(out_dir / "tensorboard"))
    print(f"Training {args.stage} on {device}: {len(frames):,} frames from {len(frames.demos)} demos; "
          f"validating on {len(val_frames):,} frames from {len(val_frames.demos)} demos; logs in {out_dir}")
    print("Label share: " + ", ".join(f"{name} {share:.1%}" for name, share in zip(ACTION_NAMES, freq)))
    print(f"Label entropy {baseline:.3f}: validation loss has to end below this")
    if args.augment:
        print("Color augmentation on: brightness x0.6-1.4, channel gains x0.75-1.25, 20% grayscale")
    if args.stack > 1:
        print(f"Frame stacking on: {args.stack} frames per input (now and every 4 steps back)")
    if args.approach_weight != 1.0:
        print(f"Approach weighting on: frames {args.approach_min}-{args.approach_steps} steps before a gain "
              f"count x{args.approach_weight:g}")

    for epoch in range(start_epoch, args.epochs):
        losses = []
        rng = np.random.default_rng([args.seed, epoch])
        # Stacks are built from whole-demo blocks (labelled and unlabelled frames): halve the chunk.
        groups = frames.chunks(rng, args.chunk_frames if args.stack == 1 else args.chunk_frames // 2)
        n_batches = sum(-(-frames.chunk_size(g) // args.batch_size) for g in groups)
        progress = tqdm(total=n_batches, desc=f"epoch {epoch + 1}/{args.epochs}")
        for group in groups:
            povs = block = positions = starts = None
            if args.stack == 1:
                povs, actions, gains = frames.load_chunk(group, with_gain=True)
            else:
                block, positions, starts, actions, gains = frames.load_chunk_frames(group)
            approach = (gains >= max(args.approach_min, 0)) & (gains <= args.approach_steps)
            weights = np.where(approach, args.approach_weight, 1.0)
            order = rng.permutation(len(actions))
            for start in range(0, len(order), args.batch_size):
                ids = order[start:start + args.batch_size]
                if args.stack == 1:
                    x = pov_to_tensor(povs[ids], device)
                else:
                    x = pov_to_tensor(gather_stack(block, positions[ids], starts[ids], args.stack), device)
                if args.augment:
                    x = augment_colors(x)              # training batches only; validation stays real
                logits = network(x)
                per_frame = train_loss_function(logits, th.from_numpy(actions[ids]).to(device))
                w = th.from_numpy(weights[ids].astype(np.float32)).to(device)
                loss = (per_frame * w).sum() / w.sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                iter_count += 1
                losses.append(loss.item())
                progress.update()
                if iter_count % 1000 == 0:
                    mean_loss = sum(losses) / len(losses)
                    writer.add_scalar("bc/loss", mean_loss, iter_count)
                    tqdm.write(f"Iteration {iter_count}. Loss {mean_loss:<10.3f}")
                    losses.clear()
                if finished():
                    break
            del povs, block, positions, starts, actions, gains, weights  # free this chunk before reading the next
            if finished():
                break
        progress.close()

        th.save({"network": network.state_dict(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch + 1, "iter_count": iter_count,
                 "sources": sources, "stage": args.stage}, checkpoint_path)
        print(f"Epoch {epoch + 1} done, checkpoint saved")
        if len(val_frames):
            val_loss, val_acc, per_action, approach_acc, approach_n = evaluate(
                network, val_frames, device, loss_function, args.approach_steps, args.approach_min,
                n_frames=args.stack)
            writer.add_scalar("val/loss", val_loss, iter_count)
            writer.add_scalar("val/accuracy", val_acc, iter_count)
            verdict = "below" if val_loss < baseline else "NOT below"
            print(f"  validation loss {val_loss:.3f} ({verdict} label entropy {baseline:.3f}), "
                  f"accuracy {val_acc:.1%}")
            print(f"  approach accuracy {approach_acc:.1%} on {approach_n:,} frames "
                  f"{args.approach_min}-{args.approach_steps} steps before a gain")
            print("  per action, accuracy / share: " + ", ".join(
                f"{name} {acc:.0%}/{share:.0%}" for name, acc, share in zip(ACTION_NAMES, per_action, freq)))
            with open(out_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps({"epoch": epoch + 1, "updates": iter_count, "val_loss": val_loss,
                                    "val_accuracy": float(val_acc), "label_entropy": baseline,
                                    "approach_accuracy": None if approach_n == 0 else float(approach_acc),
                                    "approach_window": [args.approach_min, args.approach_steps],
                                    "per_action_accuracy": [None if np.isnan(a) else float(a)
                                                            for a in per_action]}) + "\n")
            if val_loss < best_val:
                best_val, best_epoch = val_loss, epoch + 1
                th.save(network.state_dict(), out_dir / "model.pth")
                print(f"  lowest validation loss so far: saved as {out_dir / 'model.pth'}")
        if finished():
            print(f"Reached --max-updates {args.max_updates}")
            break

    if best_epoch is None:                           # no validation: keep the last epoch
        th.save(network.state_dict(), out_dir / "model.pth")
    else:
        th.save(network.state_dict(), out_dir / "model_last.pth")
        print(f"model.pth is epoch {best_epoch} (validation loss {best_val:.3f}); "
              f"the last epoch is in model_last.pth")
    writer.close()
    print(f"Trained {iter_count} updates; model at {out_dir / 'model.pth'} "
          f"(train another run with --max-updates {iter_count} to match)")


if __name__ == "__main__":
    main()
