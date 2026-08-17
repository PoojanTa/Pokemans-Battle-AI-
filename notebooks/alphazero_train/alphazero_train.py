"""Full AlphaZero train on Kaggle P100 via JAX GPU.

Loads traj from dataset `poojankumartandel/pokemon-tcg-az-train` when present,
falls back to any rl/data/traj_combined*.npz under /kaggle/input.

Exports /kaggle/working/policy_weights.json
"""

# %%
from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path

import numpy as np

IS_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if IS_KAGGLE else Path(".").resolve()
print("IS_KAGGLE", IS_KAGGLE, "WORK", WORK, flush=True)

# Prefer JAX GPU (P100 works). Torch 2.10+cu128 has no sm_60 kernels.
JAX_GPU = False
JAX_BACKEND = "none"
try:
    import jax
    import jax.numpy as jnp
    from jax import random as jax_random

    JAX_BACKEND = str(jax.default_backend())
    print("jax", jax.__version__, "devices", jax.devices(), "backend", JAX_BACKEND, flush=True)
    JAX_GPU = JAX_BACKEND == "gpu"
except Exception as e:
    print("jax probe failed:", e, flush=True)
    jnp = None  # type: ignore
    jax_random = None  # type: ignore

if not JAX_GPU:
    raise SystemExit(
        f"FATAL: Full-AZ requires JAX GPU (got backend={JAX_BACKEND}). "
        "Do not silently fall back to CPU for this kernel."
    )

EPOCHS = int(os.environ.get("AZ_EPOCHS", "60"))
BATCH = int(os.environ.get("AZ_BATCH", "256"))
LR = float(os.environ.get("AZ_LR", "3e-3"))
VALUE_W = float(os.environ.get("AZ_VALUE_W", "1.25"))
H1 = int(os.environ.get("AZ_H1", "128"))
H2 = int(os.environ.get("AZ_H2", "64"))
PA = int(os.environ.get("AZ_PA", "48"))
STATE_DIM, ACTION_DIM = 48, 24
TRAJ_NAME = os.environ.get("AZ_TRAJ", "traj_combined_full_l3.npz")


def _find_traj() -> Path:
    candidates = []
    env = os.environ.get("AZ_TRAJ_PATH", "").strip()
    if env:
        candidates.append(Path(env))
    preferred = [
        TRAJ_NAME,
        "traj_combined_full_l3f.npz",
        "traj_combined_full_l3.npz",
        "traj_combined_full_l2s.npz",
        "traj_combined_full_l2.npz",
        "traj_combined_full.npz",
        "traj_combined_v4c.npz",
        "traj_combined_v3.npz",
    ]
    roots = []
    inp = Path("/kaggle/input")
    if inp.is_dir():
        roots.extend(sorted(inp.glob("*")))
        # Nested zip layouts sometimes flatten oddly
        roots.extend(sorted(inp.glob("*/*")))
    for base in roots:
        for name in preferred:
            candidates.append(base / "rl" / "data" / name)
            candidates.append(base / name)
            candidates.append(base / "rl" / "data" / "data" / name)
        data_dir = base / "rl" / "data"
        if data_dir.is_dir():
            for p in sorted(data_dir.glob("traj_combined*.npz"), reverse=True):
                candidates.append(p)
            for p in sorted(data_dir.glob("traj_hb_*.npz"), reverse=True):
                candidates.append(p)
        if base.is_dir():
            for p in sorted(base.glob("traj_combined*.npz"), reverse=True):
                candidates.append(p)
    candidates.append(WORK / "rl" / "data" / TRAJ_NAME)
    for p in candidates:
        if p.is_file():
            return p
    # Last resort: recursive search under /kaggle/input
    if inp.is_dir():
        for p in inp.rglob("traj_combined*.npz"):
            return p
        for p in inp.rglob("traj_hb_*.npz"):
            return p
    raise FileNotFoundError(f"No traj found. looked_first={candidates[:16]}")


traj_path = _find_traj()
print("loading", traj_path, flush=True)
data = np.load(traj_path, allow_pickle=True)
np_states = data["states"].astype(np.float32)
np_actions = data["actions"].astype(np.float32)
np_masks = data["masks"].astype(np.float32)
np_teacher = data["teacher_idx"].astype(np.int64)
np_outcomes = data["outcomes"].astype(np.float32)
if "teacher_pi" in data.files:
    np_teacher_pi = data["teacher_pi"].astype(np.float32)
else:
    n, max_a = np_states.shape[0], np_masks.shape[1]
    np_teacher_pi = np.zeros((n, max_a), dtype=np.float32)
    idx = np.clip(np_teacher, 0, max_a - 1)
    np_teacher_pi[np.arange(n), idx] = 1.0
print(
    f"rows={np_states.shape[0]} device=jax-gpu epochs={EPOCHS} "
    f"arch={H1}/{H2}/{PA} value_w={VALUE_W}",
    flush=True,
)

# %%
n = np_states.shape[0]
rng = np.random.default_rng(0)
perm = rng.permutation(n)
states_n = np_states[perm]
actions_n = np_actions[perm]
masks_n = np_masks[perm]
teacher_n = np_teacher[perm]
outcomes_n = np_outcomes[perm]
tpi_n = np_teacher_pi[perm]
n_val = max(1, int(0.1 * n))
n_train = n - n_val
tr = {
    "states": states_n[:n_train],
    "actions": actions_n[:n_train],
    "masks": masks_n[:n_train],
    "teacher": teacher_n[:n_train],
    "outcomes": outcomes_n[:n_train],
    "teacher_pi": tpi_n[:n_train],
}
va = {
    "states": states_n[n_train:],
    "actions": actions_n[n_train:],
    "masks": masks_n[n_train:],
    "teacher": teacher_n[n_train:],
    "outcomes": outcomes_n[n_train:],
    "teacher_pi": tpi_n[n_train:],
}


def orth(k, shape):
    w = jax_random.normal(k, shape, dtype=jnp.float32)
    if shape[0] >= shape[1]:
        q, _ = jnp.linalg.qr(w)
        return q[: shape[0], : shape[1]]
    q, _ = jnp.linalg.qr(w.T)
    return q.T[: shape[0], : shape[1]]


keys = jax_random.split(jax_random.PRNGKey(0), 10)
params = {
    "W1": orth(keys[0], (H1, STATE_DIM)),
    "b1": jnp.zeros((H1,), dtype=jnp.float32),
    "W2": orth(keys[1], (H2, H1)),
    "b2": jnp.zeros((H2,), dtype=jnp.float32),
    "Wv": orth(keys[2], (1, H2)),
    "bv": jnp.zeros((1,), dtype=jnp.float32),
    "Wp1": orth(keys[3], (PA, H2 + ACTION_DIM)),
    "bp1": jnp.zeros((PA,), dtype=jnp.float32),
    "Wp2": orth(keys[4], (1, PA)),
    "bp2": jnp.zeros((1,), dtype=jnp.float32),
}


def _forward(p, st, ac, mk):
    h = jax.nn.relu(st @ p["W1"].T + p["b1"])
    h = jax.nn.relu(h @ p["W2"].T + p["b2"])
    v = jnp.tanh((h @ p["Wv"].T + p["bv"]).squeeze(-1))
    b, n_a, _ = ac.shape
    h_exp = jnp.repeat(h[:, None, :], n_a, axis=1)
    z = jnp.concatenate([h_exp, ac], axis=-1)
    logits = (jax.nn.relu(z @ p["Wp1"].T + p["bp1"]) @ p["Wp2"].T + p["bp2"]).squeeze(-1)
    logits = jnp.where(mk > 0.5, logits, -1e9)
    return v, logits


def _soft_ce(logits, target_pi, mk):
    logp = jax.nn.log_softmax(logits, axis=-1)
    pi = target_pi * mk
    pi = pi / jnp.maximum(pi.sum(axis=-1, keepdims=True), 1e-8)
    return -(pi * logp).sum(axis=-1).mean()


def _huber(pred, target, delta=0.5):
    err = pred - target
    abs_e = jnp.abs(err)
    quad = jnp.minimum(abs_e, delta)
    lin = abs_e - quad
    return (0.5 * quad * quad + delta * lin).mean()


def _loss(p, batch):
    st, ac, mk, tpi, oc = batch
    v, logits = _forward(p, st, ac, mk)
    return _soft_ce(logits, tpi, mk) + VALUE_W * _huber(v, oc)


loss_and_grad = jax.jit(jax.value_and_grad(_loss))
m_st = {k: jnp.zeros_like(v) for k, v in params.items()}
v_st = {k: jnp.zeros_like(x) for k, x in params.items()}
beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-4
t_step = 0
steps = 0
best_acc = -1.0
best_score = 1e9
best_params = None
best_huber = None
best_corr = None
t0 = time.time()
print(f"JAX GPU Full-AZ train rows={n_train} val={n_val} epochs={EPOCHS}", flush=True)

for ep in range(1, EPOCHS + 1):
    order = rng.permutation(n_train)
    total = 0.0
    nb = 0
    for start in range(0, n_train, BATCH):
        idx = order[start : start + BATCH]
        if len(idx) < 2:
            continue
        batch = (
            jnp.asarray(tr["states"][idx]),
            jnp.asarray(tr["actions"][idx]),
            jnp.asarray(tr["masks"][idx]),
            jnp.asarray(tr["teacher_pi"][idx]),
            jnp.asarray(tr["outcomes"][idx]),
        )
        loss, grads = loss_and_grad(params, batch)
        t_step += 1
        new_p, new_m, new_v = {}, {}, {}
        for k in params:
            g = grads[k] + wd * params[k]
            new_m[k] = beta1 * m_st[k] + (1 - beta1) * g
            new_v[k] = beta2 * v_st[k] + (1 - beta2) * (g * g)
            m_hat = new_m[k] / (1 - beta1**t_step)
            v_hat = new_v[k] / (1 - beta2**t_step)
            new_p[k] = params[k] - LR * m_hat / (jnp.sqrt(v_hat) + eps)
        params, m_st, v_st = new_p, new_m, new_v
        total += float(loss)
        nb += 1
        steps += len(idx)
    vv, logits = _forward(
        params,
        jnp.asarray(va["states"]),
        jnp.asarray(va["actions"]),
        jnp.asarray(va["masks"]),
    )
    pred = np.asarray(jnp.argmax(logits, axis=-1))
    acc = float((pred == va["teacher"]).mean())
    ce = float(_soft_ce(logits, jnp.asarray(va["teacher_pi"]), jnp.asarray(va["masks"])))
    hb = float(_huber(vv, jnp.asarray(va["outcomes"])))
    v_np = np.asarray(vv)
    o_np = va["outcomes"]
    corr = float("nan")
    if v_np.std() > 1e-8 and o_np.std() > 1e-8:
        corr = float(np.corrcoef(v_np, o_np)[0, 1])
    score = ce + VALUE_W * hb
    print(
        f"epoch {ep}/{EPOCHS} train_loss={total / max(nb, 1):.4f} "
        f"val_ce={ce:.4f} val_huber={hb:.4f} acc={acc:.3f} v_corr={corr:.3f} "
        f"score={score:.4f} device=jax-gpu",
        flush=True,
    )
    best_acc = max(best_acc, acc)
    if score < best_score:
        best_score = score
        best_huber = hb
        best_corr = corr
        best_params = {k: np.array(v) for k, v in params.items()}

if best_params is not None:
    params = {k: jnp.asarray(v) for k, v in best_params.items()}
    print(
        f"restored best val score={best_score:.4f} huber={best_huber} v_corr={best_corr}",
        flush=True,
    )

payload = {
    "version": "az1",
    "state_dim": STATE_DIM,
    "action_dim": ACTION_DIM,
    "h1": H1,
    "h2": H2,
    "pa": PA,
    "trained_steps": int(steps),
    "meta": {
        "epochs": EPOCHS,
        "rows": int(n),
        "traj": str(traj_path),
        "best_val_acc": best_acc,
        "best_val_score": best_score,
        "best_val_huber": best_huber,
        "best_val_corr": best_corr,
        "value_w": VALUE_W,
        "device": "jax-gpu",
        "jax_backend": JAX_BACKEND,
        "wall_s": time.time() - t0,
        "arch": {"h1": H1, "h2": H2, "pa": PA},
        "phase": "full_az",
        "trainer": "kaggle_jax_gpu_dataset",
    },
    "W1": np.asarray(params["W1"]).tolist(),
    "b1": np.asarray(params["b1"]).tolist(),
    "W2": np.asarray(params["W2"]).tolist(),
    "b2": np.asarray(params["b2"]).tolist(),
    "Wv": np.asarray(params["Wv"]).tolist(),
    "bv": np.asarray(params["bv"]).tolist(),
    "Wp1": np.asarray(params["Wp1"]).tolist(),
    "bp1": np.asarray(params["bp1"]).tolist(),
    "Wp2": np.asarray(params["Wp2"]).tolist(),
    "bp2": np.asarray(params["bp2"]).tolist(),
}
out = WORK / "policy_weights.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(payload, f, separators=(",", ":"))
l1 = sum(abs(x) for row in payload["W1"] for x in row)
print(f"wrote {out} steps={steps} L1(W1)={l1:.3f} wall={time.time()-t0:.1f}s", flush=True)
assert l1 > 1e-6
