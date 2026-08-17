"""Train AlphaZero-style policy+value net from teacher trajectories.

Phase B: imitation CE on teacher actions (hard or soft visit-π) + Huber on outcome.
Optionally continues from an existing checkpoint.

Examples:
  python rl/train_az.py --data rl/data/traj.npz --epochs 20 --out agents/az/policy_weights.json
  python rl/train_az.py --data /kaggle/working/traj.npz --epochs 40 --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, ConcatDataset, random_split

# repo imports
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

from model_def import H1, H2, PA, PolicyValueNet, export_json, init_orthogonal


class TrajDataset(Dataset):
    def __init__(self, path: str) -> None:
        data = np.load(path, allow_pickle=True)
        self.states = torch.from_numpy(data["states"].astype(np.float32))
        self.actions = torch.from_numpy(data["actions"].astype(np.float32))
        self.masks = torch.from_numpy(data["masks"].astype(np.float32))
        self.teacher = torch.from_numpy(data["teacher_idx"].astype(np.int64))
        self.outcomes = torch.from_numpy(data["outcomes"].astype(np.float32))
        if "teacher_pi" in data.files:
            self.teacher_pi = torch.from_numpy(data["teacher_pi"].astype(np.float32))
        else:
            # One-hot from hard labels
            n, max_a = self.states.shape[0], self.masks.shape[1]
            pi = torch.zeros((n, max_a), dtype=torch.float32)
            idx = self.teacher.clamp(min=0, max=max_a - 1)
            pi.scatter_(1, idx.unsqueeze(1), 1.0)
            self.teacher_pi = pi

    def __len__(self) -> int:
        return int(self.states.shape[0])

    def __getitem__(self, i: int):
        return (
            self.states[i],
            self.actions[i],
            self.masks[i],
            self.teacher[i],
            self.teacher_pi[i],
            self.outcomes[i],
        )


def soft_ce(logits: torch.Tensor, target_pi: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against a soft distribution (masked illegal actions)."""
    logp = F.log_softmax(logits, dim=-1)
    # Zero mass on illegal pads; renormalize target on legal set.
    pi = target_pi * masks
    denom = pi.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    pi = pi / denom
    return -(pi * logp).sum(dim=-1).mean()


def train_one_epoch(model, loader, opt, device, huber_delta: float = 0.5):
    model.train()
    total_p = 0.0
    total_v = 0.0
    n = 0
    for states, actions, masks, teacher, teacher_pi, outcomes in loader:
        states = states.to(device)
        actions = actions.to(device)
        masks = masks.to(device)
        teacher_pi = teacher_pi.to(device)
        outcomes = outcomes.to(device)

        opt.zero_grad(set_to_none=True)
        v, logits = model(states, actions)
        # Mask illegal (padded) actions
        logits = logits.masked_fill(masks < 0.5, -1e9)
        loss_p = soft_ce(logits, teacher_pi, masks)
        loss_v = F.huber_loss(v, outcomes, delta=huber_delta)
        loss = loss_p + loss_v
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bs = states.size(0)
        total_p += float(loss_p.item()) * bs
        total_v += float(loss_v.item()) * bs
        n += bs
    return total_p / max(n, 1), total_v / max(n, 1)


@torch.no_grad()
def eval_epoch(model, loader, device, huber_delta: float = 0.5):
    model.eval()
    total_p = 0.0
    total_v = 0.0
    correct = 0
    n = 0
    for states, actions, masks, teacher, teacher_pi, outcomes in loader:
        states = states.to(device)
        actions = actions.to(device)
        masks = masks.to(device)
        teacher = teacher.to(device)
        teacher_pi = teacher_pi.to(device)
        outcomes = outcomes.to(device)
        v, logits = model(states, actions)
        logits = logits.masked_fill(masks < 0.5, -1e9)
        loss_p = soft_ce(logits, teacher_pi, masks)
        loss_v = F.huber_loss(v, outcomes, delta=huber_delta)
        pred = logits.argmax(dim=-1)
        correct += int((pred == teacher).sum().item())
        bs = states.size(0)
        total_p += float(loss_p.item()) * bs
        total_v += float(loss_v.item()) * bs
        n += bs
    return total_p / max(n, 1), total_v / max(n, 1), correct / max(n, 1)


def _load_datasets(paths: list[str]) -> Dataset:
    dss = [TrajDataset(p) for p in paths]
    if len(dss) == 1:
        return dss[0]
    return ConcatDataset(dss)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="traj.npz path, or comma-separated list")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--out",
        default=os.path.join(_ROOT, "agents", "az", "policy_weights.json"),
    )
    ap.add_argument("--pt-out", default="", help="Optional torch checkpoint path")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=4, help="Early-stop epochs without validation improvement")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument(
        "--round-digits",
        type=int,
        default=6,
        help="Round exported JSON floats (0 disables useful precision; use -1 for full precision)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--h1", type=int, default=H1)
    ap.add_argument("--h2", type=int, default=H2)
    ap.add_argument("--pa", type=int, default=PA)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    paths = [p.strip() for p in args.data.split(",") if p.strip()]
    ds = _load_datasets(paths)
    n_total = len(ds)
    n_val = max(1, int(n_total * args.val_frac)) if n_total > 10 else 0
    n_train = n_total - n_val
    if n_val > 0:
        train_ds, val_ds = random_split(
            ds, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed)
        )
    else:
        train_ds, val_ds = ds, None

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=False)
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch, shuffle=False) if val_ds is not None else None
    )

    device = torch.device(args.device)
    model = PolicyValueNet(h1=args.h1, h2=args.h2, pa=args.pa).to(device)
    init_orthogonal(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(
        f"train rows={n_train} val={n_val} device={device} epochs={args.epochs} "
        f"arch={args.h1}/{args.h2}/{args.pa} files={paths} wd={args.weight_decay} "
        f"patience={args.patience}",
        flush=True,
    )
    t0 = time.time()
    best_acc = -1.0
    best_score = float("inf")
    best_state = None
    stale = 0
    steps = 0
    history = []
    for ep in range(1, args.epochs + 1):
        lp, lv = train_one_epoch(model, train_loader, opt, device)
        steps += n_train
        msg = f"epoch {ep}/{args.epochs} train_ce={lp:.4f} train_huber={lv:.4f}"
        if val_loader is not None:
            vp, vv, acc = eval_epoch(model, val_loader, device)
            gap = (vp + vv) - (lp + lv)
            msg += f"  val_ce={vp:.4f} val_huber={vv:.4f} acc={acc:.3f} gap={gap:+.4f}"
            score = vp + vv
            if acc > best_acc:
                best_acc = acc
            if score < best_score:
                best_score = score
                stale = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
        print(msg, flush=True)
        history.append(
            {
                "epoch": ep,
                "train_ce": lp,
                "train_huber": lv,
                "val_ce": vp if val_loader is not None else None,
                "val_huber": vv if val_loader is not None else None,
                "val_acc": acc if val_loader is not None else None,
                "gap": (vp + vv - lp - lv) if val_loader is not None else None,
            }
        )
        if val_loader is not None and stale >= args.patience:
            print(f"early_stop epoch={ep} best_val_loss={best_score:.4f}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"restored_best val_loss={best_score:.4f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    export_json(
        model.cpu(),
        args.out,
        trained_steps=steps,
        meta={
            "epochs": args.epochs,
            "data": paths,
            "rows": n_total,
            "best_val_acc": best_acc,
            "device": str(device),
            "wall_s": time.time() - t0,
            "arch": {"h1": args.h1, "h2": args.h2, "pa": args.pa},
            "history": history[-5:],
            "phase": "C_lite_soft_pi",
            "early_stopping": {
                "patience": args.patience,
                "best_val_loss": best_score if val_loader is not None else None,
                "stopped_epoch": len(history),
                "train_val_gap": history[-1].get("gap") if history else None,
            },
        },
        round_digits=None if args.round_digits < 0 else args.round_digits,
    )
    print(f"wrote {args.out} trained_steps={steps} wall={time.time()-t0:.1f}s")

    pt_out = args.pt_out or os.path.join(os.path.dirname(args.out), "policy.pt")
    torch.save({"model": model.state_dict(), "meta": {"steps": steps}}, pt_out)
    print(f"wrote {pt_out}")

    # Sanity: nonzero weights
    w = json.load(open(args.out, "r", encoding="utf-8"))
    s = sum(abs(x) for row in w["W1"] for x in row)
    assert s > 1e-6, "weights look zero — training failed"
    print(f"weight L1(W1)={s:.3f} OK h1={w.get('h1')} h2={w.get('h2')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
