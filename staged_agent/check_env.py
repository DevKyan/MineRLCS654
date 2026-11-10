"""
Check that this machine can run BC training and the staged agent.

    python check_env.py            # versions, Java, display, data, caches (under a minute)
    python check_env.py --launch   # also start Minecraft: observation, speed, seeding (a few minutes)

Every line ends in OK, WARN or FAIL. Exits with an error if anything FAILs.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MINERL_DATA_ROOT", ROOT / "bc-training" / "data"))
CACHE_DIR = Path(os.environ.get("BC_CACHE", DATA_DIR / "bc_cache"))
DATASETS = {"treechop": "MineRLTreechop-v0", "diamond": "MineRLObtainDiamond-v0",
            "ironpickaxe": "MineRLObtainIronPickaxe-v0"}
CONTROLLER_ITEMS = ["log", "planks", "stick", "crafting_table", "wooden_pickaxe", "cobblestone",
                    "furnace", "stone_pickaxe", "iron_ore", "iron_ingot", "iron_pickaxe", "coal"]
FAILED = []


def report(status, what, detail=""):
    if status == "FAIL":
        FAILED.append(what)
    print("{:<4}  {}{}".format(status, what, ": " + detail if detail else ""))


def version_of(module):
    return getattr(module, "__version__", "unknown")


def check_python_and_java():
    v = "{}.{}.{}".format(*sys.version_info[:3])
    known = sys.version_info[:2] in ((3, 7), (3, 8))
    report("OK" if known else "WARN", "Python", v + ("" if known else " (team image is 3.7, BC env 3.8)"))
    java = shutil.which("java")
    if not java:
        report("FAIL", "Java", "not found; MineRL needs Java 8 (JDK 8)")
        return
    out = subprocess.run([java, "-version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True).stdout.strip().splitlines()[0]
    report("OK" if '"1.8' in out else "FAIL", "Java", out + ("" if '"1.8' in out else
                                                            " (needs Java 8; Java 21 crashed Minecraft)"))


def check_packages():
    try:
        import gym
        v = version_of(gym)
        try:
            ok = tuple(int(x) for x in v.split(".")[:2]) < (0, 20)
        except ValueError:
            ok = False
        report("OK" if ok else "FAIL", "gym", v + ("" if ok else " (MineRL 0.4.4 needs < 0.20)"))
    except ImportError:
        report("FAIL", "gym", "not installed")
    try:
        import minerl
        v = version_of(minerl)
        report("OK" if v.startswith("0.4") else "WARN", "minerl", v)
    except ImportError:
        report("FAIL", "minerl", "not installed")
    for name in ("numpy", "tqdm"):
        try:
            report("OK", name, version_of(__import__(name)))
        except ImportError:
            report("FAIL", name, "not installed (pip install {})".format(name))
    try:
        import torch
        cuda = torch.cuda.is_available()
        report("OK", "torch", "{} | CUDA {}".format(
            torch.__version__, "available: " + torch.cuda.get_device_name(0) if cuda else "not available (CPU training is slow)"))
        from torch.utils.tensorboard import SummaryWriter  # noqa: F401
        report("OK", "tensorboard", "importable")
    except ImportError as e:
        report("FAIL", "torch / tensorboard", str(e))
    try:
        import stable_baselines3
        report("OK", "stable-baselines3", version_of(stable_baselines3))
    except ImportError:
        report("WARN", "stable-baselines3", "not installed (only needed for PPO)")


def check_display():
    if not sys.platform.startswith("linux"):
        report("OK", "display", "not Linux; Minecraft uses the desktop")
        return
    display = os.environ.get("DISPLAY")
    if not display:
        report("FAIL", "display", "DISPLAY not set; start Xvfb (the container entrypoint does this)")
        return
    if not shutil.which("xdpyinfo"):
        report("WARN", "display", "DISPLAY={} but xdpyinfo is missing, so it can't be checked".format(display))
        return
    ok = subprocess.run(["xdpyinfo", "-display", display], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL).returncode == 0
    report("OK" if ok else "FAIL", "display", "X server on {} {}".format(
        display, "is running" if ok else "is NOT running; start Xvfb {} &".format(display)))


def check_data():
    import numpy as np
    report("OK" if DATA_DIR.is_dir() else "FAIL", "MINERL_DATA_ROOT", str(DATA_DIR))
    for source, folder in DATASETS.items():
        root = DATA_DIR / folder
        demos = sorted(d for d in root.glob("*") if (d / "rendered.npz").exists()) if root.is_dir() else []
        if not demos:
            report("FAIL", "dataset " + folder, "no demos with rendered.npz in " + str(root))
            continue
        detail = "{} demos".format(len(demos))
        if source == "diamond":
            first = np.load(demos[0] / "rendered.npz")
            has_inventory = "observation$inventory$stone_pickaxe" in first
            diamonds = sum(float(np.max(np.load(d / "rendered.npz")["reward"], initial=0)) >= 1024
                           for d in demos)
            detail += "; inventory {}; {} demos earn the 1024 diamond reward".format(
                "present" if has_inventory else "MISSING", diamonds)
            if not has_inventory:
                report("FAIL", "dataset " + folder, detail + " (stage segments need inventory)")
                continue
            if diamonds == 0:
                report("WARN", "dataset " + folder, detail + " (no find_diamond training data)")
                continue
        report("OK", "dataset " + folder, detail)


def check_caches_and_weights():
    caches = sorted(CACHE_DIR.glob("*/*/info.json")) if CACHE_DIR.is_dir() else []
    if caches:
        for info in caches:
            report("OK", "cache", str(info.parent.relative_to(CACHE_DIR)))
    else:
        report("WARN", "cache", "none yet in {} (built by bc_data.py)".format(CACHE_DIR))
    old = [p.parent.name for p in CACHE_DIR.glob("*/info.json")] if CACHE_DIR.is_dir() else []
    if old:
        report("WARN", "old-layout caches", "{} in {} are from before stages; safe to delete".format(old, CACHE_DIR))
    for path, what in ((ROOT / "models" / "chop_all.pth", "BC chop model (default chop policy)"),
                       (ROOT / "models" / "iron_all.pth", "BC find_iron model (default find_iron policy)"),
                       (ROOT.parent / "standalone" / "another_potato.pth", "stock BC weights")):
        report("OK" if path.exists() else "WARN", what, str(path.resolve()))


def check_launch():
    import numpy as np
    import gym
    import minerl  # noqa: F401
    from evaluation import wrap_env

    t0 = time.time()
    policy_env, raw, _ = wrap_env(gym.make("MineRLObtainDiamond-v0").env, 18_000)

    def first_frame(seed):
        policy_env.seed(seed)
        policy_env.reset()
        return raw.last_raw_observation["pov"].astype(np.float32)

    a = first_frame(0)
    report("OK", "MineRL launch", "ObtainDiamond reset in {:.0f}s".format(time.time() - t0))
    obs = raw.last_raw_observation
    missing = [k for k in ("pov", "inventory", "equipped_items") if k not in obs]
    report("FAIL" if missing else "OK", "observation keys", "missing {}".format(missing) if missing
           else "pov {}, inventory, equipped_items".format(obs["pov"].shape))
    missing = [i for i in CONTROLLER_ITEMS if i not in obs.get("inventory", {})]
    report("FAIL" if missing else "OK", "inventory items the controller reads",
           "missing {}".format(missing) if missing else "all {} present".format(len(CONTROLLER_ITEMS)))

    n, t0 = 300, time.time()
    for _ in range(n):
        policy_env.step(0)
    sps = n / (time.time() - t0)
    report("OK", "speed", "{:.0f} steps/s -> a full 18,000-step episode takes {:.0f} min; "
                          "50 such episodes about {:.1f} h".format(sps, 18_000 / sps / 60, 50 * 18_000 / sps / 3600))

    same = float(np.abs(first_frame(0) - a).mean())
    other = float(np.abs(first_frame(1) - a).mean())
    works = same < 0.5 * other
    report("OK" if works else "WARN", "seeding",
           "same-seed frame difference {:.1f} vs different-seed {:.1f}{}".format(
               same, other, "" if works else " (seeding may not work: runs would use different worlds)"))
    try:
        policy_env.close()
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--launch", action="store_true", help="also start Minecraft (a few minutes)")
    args = parser.parse_args()
    check_python_and_java()
    check_packages()
    check_display()
    check_data()
    check_caches_and_weights()
    if args.launch and not FAILED:
        check_launch()
    elif args.launch:
        print("skipping --launch until the FAIL lines above are fixed")
    print("\n{}".format("All required checks passed." if not FAILED else "FAILED: " + ", ".join(FAILED)))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
