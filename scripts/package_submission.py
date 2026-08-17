"""
Build submission/submission.tar.gz with top-level main.py, deck.csv, and cg/.

Copies (does not move) official sample cg/ binaries and sources into a staging
folder, then packs with tar. Does not modify sample_submission/ or ptcg_engine/.

Example:
  python scripts/package_submission.py
  python scripts/package_submission.py --agent-dir agents/search --out submission/submission.tar.gz
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
import tempfile


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _official_sample_dir() -> str:
    return os.path.join(_repo_root(), "sample_submission", "sample_submission")


def package(agent_dir: str, out_path: str, cg_source: str | None = None) -> str:
    agent_dir = os.path.abspath(agent_dir)
    out_path = os.path.abspath(out_path)
    cg_source = os.path.abspath(cg_source or os.path.join(_official_sample_dir(), "cg"))

    main_py = os.path.join(agent_dir, "main.py")
    deck_csv = os.path.join(agent_dir, "deck.csv")
    if not os.path.isfile(main_py):
        raise FileNotFoundError(main_py)
    if not os.path.isfile(deck_csv):
        raise FileNotFoundError(deck_csv)
    if not os.path.isdir(cg_source):
        raise FileNotFoundError(cg_source)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cabt_sub_") as staging:
        # Always ship main.py + deck.csv at archive top level.
        shutil.copy2(main_py, os.path.join(staging, "main.py"))
        shutil.copy2(deck_csv, os.path.join(staging, "deck.csv"))

        # Multi-file agents: flatten sibling .py modules next to main.py so
        # `import belief` works under Kaggle exec() (sys.path = agent root).
        # Skip private scratch files (_*.py) and anything under subpackages
        # that would not be importable without package layout.
        for name in sorted(os.listdir(agent_dir)):
            if name in ("main.py", "deck.csv"):
                continue
            src = os.path.join(agent_dir, name)
            if name.endswith(".py") and not name.startswith("_") and os.path.isfile(src):
                shutil.copy2(src, os.path.join(staging, name))
            elif name in ("policy_weights.json", "weights.json", "policy.pt", "weights.pt") and os.path.isfile(src):
                shutil.copy2(src, os.path.join(staging, name))
            elif name == "templates" and os.path.isdir(src):
                shutil.copytree(
                    src,
                    os.path.join(staging, "templates"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
                )

        shutil.copytree(
            cg_source,
            os.path.join(staging, "cg"),
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )

        # Validate expected top-level layout before packing
        required = ["main.py", "deck.csv", "cg"]
        for name in required:
            if not os.path.exists(os.path.join(staging, name)):
                raise RuntimeError(f"staging missing {name}")

        if os.path.isfile(out_path):
            os.remove(out_path)

        with tarfile.open(out_path, "w:gz") as tar:
            for name in sorted(os.listdir(staging)):
                tar.add(os.path.join(staging, name), arcname=name)

    # Report archive members (top-level)
    with tarfile.open(out_path, "r:gz") as tar:
        members = tar.getnames()
    top = sorted({m.split("/")[0].split("\\")[0] for m in members})
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"wrote {out_path} ({size_mb:.2f} MiB)")
    print(f"top-level: {top}")
    print(f"members:   {len(members)}")
    extra_py = sorted(m for m in top if m.endswith(".py") and m != "main.py")
    if extra_py:
        print(f"extra modules: {extra_py}")
    if size_mb > 197.7:
        print("WARNING: archive exceeds 197.7 MiB competition limit")
    missing = {"main.py", "deck.csv", "cg"} - set(top)
    if missing:
        raise RuntimeError(f"archive missing top-level entries: {missing}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Package cabt submission.tar.gz")
    parser.add_argument(
        "--agent-dir",
        default=os.path.join(_repo_root(), "agents", "search"),
    )
    parser.add_argument(
        "--out",
        default=os.path.join(_repo_root(), "submission", "submission.tar.gz"),
    )
    parser.add_argument(
        "--cg-source",
        default="",
        help="Directory to copy cg/ from (default: official sample)",
    )
    args = parser.parse_args()
    package(args.agent_dir, args.out, args.cg_source or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
