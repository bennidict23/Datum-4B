"""Pinned sources shared by the simulator and the isolated RL runtime."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCES = {
    "libero": ("Lifelong-Robot-Learning/LIBERO", "8f1084e3132a39270c3a13ebe37270a43ece2a01"),
    "pear": ("mit-han-lab/pear", "faff47472fe2a4f66ed6503e9a711fa239ced223"),
}


def checkout(dest: Path, name: str):
    repo, revision = SOURCES[name]
    git = ["git", "-C", str(dest)]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(
        git + ["fetch", "--quiet", "--depth=1", f"https://github.com/{repo}.git", revision],
        check=True,
    )
    subprocess.run(git + ["checkout", "-q", "--detach", revision], check=True)


def sources(root: Path, fetch: bool):
    """Use immutable upstream revisions. Never overwrite an existing checkout."""
    for name, (repo, revision) in SOURCES.items():
        dest = root / name
        if not dest.exists() and fetch:
            root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=root) as tmp:
                checkout(Path(tmp), name)
                Path(tmp).rename(dest)
        if not (dest / ".git").exists():
            raise ValueError(f"missing {name} checkout in {root}. Use --fetch on the first run")
        head = subprocess.check_output(["git", "-C", dest, "rev-parse", "HEAD"], text=True)
        if head.strip() != revision:
            raise ValueError(f"{name} version mismatch. Expected {revision} in {dest}")
        sys.path.insert(0, str(dest))
