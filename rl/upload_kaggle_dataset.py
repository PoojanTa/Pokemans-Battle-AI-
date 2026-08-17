"""Upload rl/ + agents/az sources (+ optional traj npz) as a Kaggle dataset."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_SLUG = "pokemon-tcg-az-train"
USER = "poojankumartandel"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--with-data",
        action="store_true",
        help="Include rl/data/traj_*.npz for GPU train-from-precomputed",
    )
    ap.add_argument("-m", "--message", default="az train sources + traj")
    args = ap.parse_args()

    staging = os.path.join(ROOT, "notebooks", "_az_dataset_staging")
    if os.path.isdir(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)

    # Flat trees (no nested zip-of-zip). Kaggle -r zip wraps the folder once.
    ignore_py = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pt", "*.log")
    shutil.copytree(
        os.path.join(ROOT, "rl"),
        os.path.join(staging, "rl"),
        ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "*.pt", "*.log", "data" if not args.with_data else "nevermatch"
        ),
    )
    data_dst = os.path.join(staging, "rl", "data")
    os.makedirs(data_dst, exist_ok=True)
    if args.with_data:
        data_src = os.path.join(ROOT, "rl", "data")
        for name in os.listdir(data_src):
            if name.endswith(".npz") and (
                name.startswith("traj_")
                or name in ("traj.npz", "traj_combined_v3.npz", "traj_combined_full.npz")
            ):
                shutil.copy2(os.path.join(data_src, name), os.path.join(data_dst, name))
                print("packed", name)

    # Marker so kernels can find the repo root even if layout is nested
    with open(os.path.join(staging, "REPO_ROOT_MARKER.txt"), "w", encoding="utf-8") as f:
        f.write("pokemon-tcg-az-train\n")

    az_dst = os.path.join(staging, "agents", "az")
    os.makedirs(az_dst, exist_ok=True)
    for name in (
        "encode.py",
        "net.py",
        "rl_prior.py",
        "heuristics.py",
        "belief.py",
        "search_ismcts.py",
        "main.py",
        "deck.csv",
    ):
        src = os.path.join(ROOT, "agents", "az", name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(az_dst, name))
    tsrc = os.path.join(ROOT, "agents", "az", "templates")
    if os.path.isdir(tsrc):
        shutil.copytree(tsrc, os.path.join(az_dst, "templates"))
    heur = os.path.join(ROOT, "agents", "heuristic")
    shutil.copytree(
        heur,
        os.path.join(staging, "agents", "heuristic"),
        ignore=ignore_py,
    )

    # Sanity: flat paths the kernel expects
    assert os.path.isfile(os.path.join(staging, "rl", "train_az.py")), "missing rl/train_az.py"
    assert os.path.isfile(os.path.join(staging, "agents", "az", "encode.py")), "missing encode"

    meta = {
        "title": "pokemon-tcg-az-train",
        "id": f"{USER}/{DATASET_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(os.path.join(staging, "dataset-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    env = os.environ.copy()
    env["KAGGLE_CONFIG_DIR"] = os.path.expanduser("~/.kaggle")
    # Prefer version (dataset already exists); fall back to create
    r2 = subprocess.run(
        ["kaggle", "datasets", "version", "-p", staging, "-m", args.message, "-r", "zip"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    print(r2.stdout)
    print(r2.stderr)
    if r2.returncode == 0:
        return 0
    r = subprocess.run(
        ["kaggle", "datasets", "create", "-p", staging, "-r", "zip"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    print(r.stdout)
    print(r.stderr)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
