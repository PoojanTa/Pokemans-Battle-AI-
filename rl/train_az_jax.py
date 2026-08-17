"""Train PolicyValueNet with JAX/NumPy when torch is unavailable.

Same data format + JSON export as train_az.py (CPU-safe ladder weights).

  python rl/train_az_jax.py --data rl/data/traj_combined_v3.npz --epochs 55 \\
      --out agents/az/policy_weights.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import jax
import jax.numpy as jnp
from jax import random

# Mirror model_def dims without importing torch-backed model_def.
STATE_DIM = 48
ACTION_DIM = 24
H1 = 128
H2 = 64
PA = 48


def _load_npz(paths: list[str]) -> dict[str, np.ndarray]:
    parts = []
    for p in paths:
        d = np.load(p, allow_pickle=True)
        states = d["states"].astype(np.float32)
        actions = d["actions"].astype(np.float32)
        masks = d["masks"].astype(np.float32)
        teacher = d["teacher_idx"].astype(np.int64)
        outcomes = d["outcomes"].astype(np.float32)
        if "teacher_pi" in d.files:
            teacher_pi = d["teacher_pi"].astype(np.float32)
        else:
            n, max_a = states.shape[0], masks.shape[1]
            teacher_pi = np.zeros((n, max_a), dtype=np.float32)
            idx = np.clip(teacher, 0, max_a - 1)
            teacher_pi[np.arange(n), idx] = 1.0
        parts.append(
            {
                "states": states,
                "actions": actions,
                "masks": masks,
                "teacher": teacher,
                "teacher_pi": teacher_pi,
                "outcomes": outcomes,
            }
        )
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def _init_params(key: jax.Array, h1: int, h2: int, pa: int) -> dict[str, jnp.ndarray]:
    keys = random.split(key, 10)

    def orth(k, shape):
        w = random.normal(k, shape, dtype=jnp.float32)
        # simplified orthogonal-ish: QR on tall/wide
        if shape[0] >= shape[1]:
            q, _ = jnp.linalg.qr(w)
            return q[: shape[0], : shape[1]]
        q, _ = jnp.linalg.qr(w.T)
        return q.T[: shape[0], : shape[1]]

    return {
        "W1": orth(keys[0], (h1, STATE_DIM)),
        "b1": jnp.zeros((h1,), dtype=jnp.float32),
        "W2": orth(keys[1], (h2, h1)),
        "b2": jnp.zeros((h2,), dtype=jnp.float32),
        "Wv": orth(keys[2], (1, h2)),
        "bv": jnp.zeros((1,), dtype=jnp.float32),
        "Wp1": orth(keys[3], (pa, h2 + ACTION_DIM)),
        "bp1": jnp.zeros((pa,), dtype=jnp.float32),
        "Wp2": orth(keys[4], (1, pa)),
        "bp2": jnp.zeros((1,), dtype=jnp.float32),
    }


def _forward(params, states, actions, masks):
    # states (B,S), actions (B,A,D), masks (B,A)
    h = jax.nn.relu(states @ params["W1"].T + params["b1"])
    h = jax.nn.relu(h @ params["W2"].T + params["b2"])
    v = jnp.tanh((h @ params["Wv"].T + params["bv"]).squeeze(-1))
    b, n_a, _ = actions.shape
    h_exp = jnp.repeat(h[:, None, :], n_a, axis=1)
    z = jnp.concatenate([h_exp, actions], axis=-1)
    logits = (jax.nn.relu(z @ params["Wp1"].T + params["bp1"]) @ params["Wp2"].T + params["bp2"]).squeeze(
        -1
    )
    logits = jnp.where(masks > 0.5, logits, -1e9)
    return v, logits


def _soft_ce(logits, target_pi, masks):
    logp = jax.nn.log_softmax(logits, axis=-1)
    pi = target_pi * masks
    denom = jnp.maximum(pi.sum(axis=-1, keepdims=True), 1e-8)
    pi = pi / denom
    return -(pi * logp).sum(axis=-1).mean()


def _huber(pred, target, delta=0.5):
    err = pred - target
    abs_e = jnp.abs(err)
    quad = jnp.minimum(abs_e, delta)
    lin = abs_e - quad
    return (0.5 * quad * quad + delta * lin).mean()


def _loss(params, batch, value_w: float = 1.25):
    states, actions, masks, teacher_pi, outcomes = batch
    v, logits = _forward(params, states, actions, masks)
    return _soft_ce(logits, teacher_pi, masks) + value_w * _huber(v, outcomes)


def _export_json(params, path: str, trained_steps: int, meta: dict[str, Any], h1, h2, pa) -> None:
    def tolist(x):
        return np.asarray(x).tolist()

    payload = {
        "version": "az1",
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "h1": int(h1),
        "h2": int(h2),
        "pa": int(pa),
        "trained_steps": int(trained_steps),
        "meta": meta,
        "W1": tolist(params["W1"]),
        "b1": tolist(params["b1"]),
        "W2": tolist(params["W2"]),
        "b2": tolist(params["b2"]),
        "Wv": tolist(params["Wv"]),
        "bv": tolist(params["bv"]),
        "Wp1": tolist(params["Wp1"]),
        "bp1": tolist(params["bp1"]),
        "Wp2": tolist(params["Wp2"]),
        "bp2": tolist(params["bp2"]),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default=os.path.join(_ROOT, "agents", "az", "policy_weights.json"))
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--h1", type=int, default=H1)
    ap.add_argument("--h2", type=int, default=H2)
    ap.add_argument("--pa", type=int, default=PA)
    ap.add_argument("--value-w", type=float, default=1.25, help="Huber value-loss weight (calibration)")
    ap.add_argument("--phase", default="C_closed_loop")
    args = ap.parse_args()

    paths = [p.strip() for p in args.data.split(",") if p.strip()]
    data = _load_npz(paths)
    n = data["states"].shape[0]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    for k in data:
        data[k] = data[k][perm]
    n_val = max(1, int(n * args.val_frac)) if n > 10 else 0
    n_train = n - n_val
    train = {k: v[:n_train] for k, v in data.items()}
    val = {k: v[n_train:] for k, v in data.items()} if n_val else None

    key = random.PRNGKey(args.seed)
    params = _init_params(key, args.h1, args.h2, args.pa)
    # Adam state
    m = {k: jnp.zeros_like(v) for k, v in params.items()}
    v = {k: jnp.zeros_like(x) for k, x in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    wd = 1e-4
    value_w = float(args.value_w)
    backend = str(jax.default_backend())
    devices = [str(d) for d in jax.devices()]

    def _loss_w(params, batch):
        return _loss(params, batch, value_w)

    loss_and_grad = jax.jit(jax.value_and_grad(_loss_w))

    print(
        f"train rows={n_train} val={n_val} device=jax-{backend} devices={devices} "
        f"epochs={args.epochs} arch={args.h1}/{args.h2}/{args.pa} "
        f"value_w={value_w} files={paths}",
        flush=True,
    )
    t0 = time.time()
    best_acc = -1.0
    best_score = 1e9
    best_params = None
    best_huber = None
    best_corr = None
    steps = 0
    history = []
    t_step = 0

    for ep in range(1, args.epochs + 1):
        order = rng.permutation(n_train)
        total_loss = 0.0
        nb = 0
        for start in range(0, n_train, args.batch):
            idx = order[start : start + args.batch]
            if len(idx) < 2:
                continue
            batch = (
                jnp.asarray(train["states"][idx]),
                jnp.asarray(train["actions"][idx]),
                jnp.asarray(train["masks"][idx]),
                jnp.asarray(train["teacher_pi"][idx]),
                jnp.asarray(train["outcomes"][idx]),
            )
            loss, grads = loss_and_grad(params, batch)
            t_step += 1
            new_params = {}
            new_m = {}
            new_v = {}
            for k in params:
                g = grads[k] + wd * params[k]
                new_m[k] = beta1 * m[k] + (1 - beta1) * g
                new_v[k] = beta2 * v[k] + (1 - beta2) * (g * g)
                m_hat = new_m[k] / (1 - beta1**t_step)
                v_hat = new_v[k] / (1 - beta2**t_step)
                new_params[k] = params[k] - args.lr * m_hat / (jnp.sqrt(v_hat) + eps)
            params, m, v = new_params, new_m, new_v
            total_loss += float(loss)
            nb += 1
            steps += len(idx)
        msg = f"epoch {ep}/{args.epochs} train_loss={total_loss / max(nb, 1):.4f}"
        if val is not None and n_val > 0:
            vv, logits = _forward(
                params,
                jnp.asarray(val["states"]),
                jnp.asarray(val["actions"]),
                jnp.asarray(val["masks"]),
            )
            pred = np.asarray(jnp.argmax(logits, axis=-1))
            acc = float((pred == val["teacher"]).mean())
            # soft ce for logging
            ce = float(
                _soft_ce(logits, jnp.asarray(val["teacher_pi"]), jnp.asarray(val["masks"]))
            )
            hb = float(_huber(vv, jnp.asarray(val["outcomes"])))
            v_np = np.asarray(vv)
            o_np = val["outcomes"]
            corr = float("nan")
            if v_np.std() > 1e-8 and o_np.std() > 1e-8:
                corr = float(np.corrcoef(v_np, o_np)[0, 1])
            score = ce + value_w * hb
            msg += (
                f"  val_ce={ce:.4f} val_huber={hb:.4f} acc={acc:.3f} "
                f"v_corr={corr:.3f} score={score:.4f}"
            )
            if acc > best_acc:
                best_acc = acc
            if score < best_score:
                best_score = score
                best_huber = hb
                best_corr = corr
                best_params = {k: np.array(v) for k, v in params.items()}
        print(msg, flush=True)
        history.append({"epoch": ep, "train_loss": total_loss / max(nb, 1)})

    if best_params is not None:
        params = {k: jnp.asarray(v) for k, v in best_params.items()}
        print(
            f"restored best val score={best_score:.4f} huber={best_huber} "
            f"v_corr={best_corr} (not last epoch)",
            flush=True,
        )

    meta = {
        "epochs": args.epochs,
        "data": paths,
        "rows": n,
        "best_val_acc": best_acc,
        "best_val_score": best_score if best_score < 1e8 else None,
        "best_val_huber": best_huber,
        "best_val_corr": best_corr,
        "value_w": value_w,
        "device": f"jax-{backend}",
        "jax_devices": devices,
        "wall_s": time.time() - t0,
        "arch": {"h1": args.h1, "h2": args.h2, "pa": args.pa},
        "history": history[-5:],
        "phase": args.phase,
        "trainer": "train_az_jax",
    }
    _export_json(params, args.out, steps, meta, args.h1, args.h2, args.pa)
    w = json.load(open(args.out, encoding="utf-8"))
    s = sum(abs(x) for row in w["W1"] for x in row)
    assert s > 1e-6
    print(f"wrote {args.out} trained_steps={steps} wall={time.time()-t0:.1f}s L1(W1)={s:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
