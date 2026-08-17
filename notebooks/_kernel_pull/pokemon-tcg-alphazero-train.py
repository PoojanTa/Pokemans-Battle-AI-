"""
AlphaZero GPU train kernel (self-contained Phase B).

Vendored: ./rl/train_az.py, ./rl/model_def.py, ./data/traj_*.npz
Does NOT depend on dataset mount (dataset_sources kept as optional extra).

Exports /kaggle/working/policy_weights.json + policy.pt
"""

# %% [markdown]
# # AlphaZero train — Pokémon TCG AI Battle (GPU Phase B)

# %%
import os, sys, json, time, subprocess, shutil
from pathlib import Path

IS_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if IS_KAGGLE else Path(".").resolve()
# Script dir: on Kaggle script kernels this is often /kaggle/working or alongside sources
SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in dir() else Path.cwd()
for cand in (SCRIPT_DIR, WORK, Path("/kaggle/working"), Path(".")):
    if (cand / "rl" / "train_az.py").is_file() or (cand / "data").is_dir():
        SCRIPT_DIR = cand
        break
print("IS_KAGGLE", IS_KAGGLE, "WORK", WORK, "SCRIPT_DIR", SCRIPT_DIR, flush=True)
print("script listing", sorted(p.name for p in SCRIPT_DIR.iterdir())[:40], flush=True)

# %%
try:
    import torch
    import numpy as np
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch", "numpy"])
    import torch
    import numpy as np

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = int(os.environ.get("AZ_EPOCHS", "60" if IS_KAGGLE else "40"))
HEUR_MAX = int(os.environ.get("AZ_HEUR_MAX", "5500"))
print(f"EPOCHS={EPOCHS} DEVICE={DEVICE} HEUR_MAX={HEUR_MAX}", flush=True)

# %%
# Resolve train script + data (vendored first, then dataset input)
def _find_files():
    roots = [
        SCRIPT_DIR,
        WORK / "repo",
        Path("/kaggle/input/pokemon-tcg-az-train"),
        WORK,
    ]
    train_py = None
    model_dir = None
    data_files: list[Path] = []
    for root in roots:
        if not root.exists():
            print("skip missing root", root, flush=True)
            continue
        print("scan root", root, "children", [p.name for p in root.iterdir()][:30], flush=True)
        # unzip if needed
        for z in root.glob("*.zip"):
            dest = WORK / "repo"
            dest.mkdir(exist_ok=True)
            print("unzip", z, "->", dest, flush=True)
            shutil.unpack_archive(str(z), str(dest / z.stem) if z.stem in ("rl", "agents") else str(dest))
            roots.append(dest)
        tp = root / "rl" / "train_az.py"
        if tp.is_file() and train_py is None:
            train_py = tp
            model_dir = root / "rl"
        for p in list(root.glob("data/traj_*.npz")) + list(root.rglob("traj_*.npz")):
            if p.is_file() and p.stat().st_size > 1000:
                data_files.append(p)
    # de-dupe data by name preferring larger / newer
    by_name: dict[str, Path] = {}
    for p in data_files:
        prev = by_name.get(p.name)
        if prev is None or p.stat().st_size >= prev.stat().st_size:
            by_name[p.name] = p
    return train_py, model_dir, list(by_name.values())


train_py, model_dir, data_files = _find_files()
print("train_py", train_py, "data", [p.name for p in data_files], flush=True)
assert train_py is not None and train_py.is_file(), "vendored rl/train_az.py missing from kernel sources"
assert data_files, "no traj_*.npz found in kernel data/ or dataset"

# Prefer soft files + capped heur via combine if available
soft = [p for p in data_files if "mcts" in p.name or "iter" in p.name]
heur = [p for p in data_files if "heur" in p.name]
combine_py = train_py.parent / "combine_traj.py"
combined = WORK / "traj_combined_gpu.npz"
if soft and combine_py.is_file():
    cmd = [
        sys.executable, str(combine_py),
        "--soft", ",".join(str(p) for p in soft),
        "--out", str(combined),
        "--heur-max", str(HEUR_MAX),
        "--seed", "0",
    ]
    if heur:
        cmd.extend(["--heur", ",".join(str(p) for p in heur)])
    print("combine:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(train_py.parent.parent))
    data_arg = str(combined)
else:
    data_arg = ",".join(str(p) for p in data_files)

weights_path = WORK / "policy_weights.json"
pt_path = WORK / "policy.pt"

# %%
print("=== Phase B: train policy+value on", DEVICE, "===", flush=True)
t0 = time.time()
cmd = [
    sys.executable, str(train_py),
    "--data", data_arg,
    "--epochs", str(EPOCHS),
    "--batch", "256",
    "--lr", "3e-3",
    "--device", DEVICE,
    "--out", str(weights_path),
    "--pt-out", str(pt_path),
    "--h1", os.environ.get("AZ_H1", "128"),
    "--h2", os.environ.get("AZ_H2", "64"),
    "--pa", os.environ.get("AZ_PA", "48"),
]
print(" ".join(cmd), flush=True)
subprocess.check_call(cmd, cwd=str(train_py.parent))
print(f"Phase B done in {time.time()-t0:.1f}s", flush=True)

meta = json.load(open(weights_path, encoding="utf-8"))
print("trained_steps", meta.get("trained_steps"), "arch", meta.get("h1"), meta.get("h2"), meta.get("pa"), flush=True)
print("best_val_acc", (meta.get("meta") or {}).get("best_val_acc"), flush=True)
print("DONE", weights_path, "size", weights_path.stat().st_size, flush=True)
