"""
Fix MineRL 0.4.4's "Could not find com.github.SpongePowered:MixinGradle:dcfaf61".

The build plugin MineRL pins is no longer hosted anywhere. A community copy of the
same jar is on GitHub (verityw/MixinGradle-dcfaf61, from MineDojo issue #113). This
script points MineRL's Minecraft build at a local clone of it:

    git clone https://github.com/verityw/MixinGradle-dcfaf61.git ~/mixin-repo/MixinGradle-dcfaf61
    pip download minerl==0.4.4 --no-deps --no-binary :all:
    tar -xzf minerl-0.4.4.tar.gz
    python patch_minerl_build.py minerl-0.4.4 ~/mixin-repo
    pip install ./minerl-0.4.4

Two edits to minerl/Malmo/Minecraft/build.gradle: add the local folder as the first
plugin repository, and use the jar's local name. Each edit must match exactly once
or nothing is written. Running it again on a patched file changes nothing.
"""

import sys
from pathlib import Path

OLD_CLASSPATH = "classpath('com.github.SpongePowered:MixinGradle:dcfaf61'){ // 0.6"
NEW_CLASSPATH = "classpath('MixinGradle-dcfaf61:MixinGradle:dcfaf61'){ // 0.6"
REPO_ANCHOR = "    repositories {\n\n        maven { url 'https://jitpack.io' }\n"
JAR = Path("MixinGradle-dcfaf61", "MixinGradle", "dcfaf61", "MixinGradle-dcfaf61.jar")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    gradle = Path(sys.argv[1]).expanduser().resolve() / "minerl" / "Malmo" / "Minecraft" / "build.gradle"
    repo = Path(sys.argv[2]).expanduser().resolve()
    if not gradle.exists():
        sys.exit("No build.gradle at {} (pass the extracted minerl-0.4.4 folder)".format(gradle))
    if not (repo / JAR).exists():
        sys.exit("No jar at {} (pass the folder that CONTAINS MixinGradle-dcfaf61)".format(repo / JAR))

    text = gradle.read_text()
    if NEW_CLASSPATH in text:
        print("Already patched:", gradle)
        return
    local_repo = "        maven {{ url '{}' }}  // local copy of MixinGradle dcfaf61\n".format(repo.as_uri())
    for anchor in (OLD_CLASSPATH, REPO_ANCHOR):
        if text.count(anchor) != 1:
            sys.exit("Expected text found {} times (need 1); nothing written:\n{}".format(
                text.count(anchor), anchor))
    text = text.replace(OLD_CLASSPATH, NEW_CLASSPATH)
    text = text.replace(REPO_ANCHOR, REPO_ANCHOR.replace("\n\n", "\n" + local_repo, 1))
    gradle.write_text(text)
    print("Patched", gradle)
    print("  plugin repository added:", repo.as_uri())
    print("  classpath now:", NEW_CLASSPATH)


if __name__ == "__main__":
    main()
