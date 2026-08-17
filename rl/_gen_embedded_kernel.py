"""Generate notebooks/alphazero_train/alphazero_train.py with embedded traj b64."""
from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
npz_path = ROOT / "rl" / "data" / "traj_combined_v3.npz"
out_path = ROOT / "notebooks" / "alphazero_train" / "alphazero_train.py"

b64 = base64.b64encode(npz_path.read_bytes()).decode("ascii")
lines = "\n".join(b64[i : i + 120] for i in range(0, len(b64), 120))

script = f'''"""Self-contained AlphaZero Phase B GPU train (embedded traj v3).

No dataset mount required. Uses torch CUDA when available.
Exports /kaggle/working/policy_weights.json
"""

# %%
import os, sys, json, time, base64, io, subprocess
from pathlib import Path
import numpy as np

IS_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if IS_KAGGLE else Path(".").resolve()
print("IS_KAGGLE", IS_KAGGLE, "WORK", WORK, flush=True)

# P100 = sm_60. Current Kaggle torch wheels only ship sm_70+. Pin cu118 2.1.2.
if IS_KAGGLE:
    try:
        print("Installing torch==2.1.2+cu118 for P100 sm_60...", flush=True)
        subprocess.check_call(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "torch==2.1.2+cu118",
                "--index-url", "https://download.pytorch.org/whl/cu118",
            ]
        )
    except Exception as e:
        print("torch cu118 install failed:", e, flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    try:
        print("cuda device", torch.cuda.get_device_name(0), flush=True)
        print("cuda capability", torch.cuda.get_device_capability(0), flush=True)
    except Exception as e:
        print("cuda info failed:", e, flush=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    try:
        torch.zeros(1, device="cuda")
        print("torch CUDA usable", flush=True)
    except Exception as e:
        print("CUDA unusable (likely sm_60/P100 vs torch wheel):", e, flush=True)
        DEVICE = "cpu"
try:
    import jax
    print("jax", jax.__version__, "devices", jax.devices(), "backend", jax.default_backend(), flush=True)
except Exception as e:
    print("jax probe failed:", e, flush=True)
EPOCHS = int(os.environ.get("AZ_EPOCHS", "55"))
BATCH = int(os.environ.get("AZ_BATCH", "256"))
LR = float(os.environ.get("AZ_LR", "3e-3"))
H1, H2, PA = 128, 64, 48
STATE_DIM, ACTION_DIM = 48, 24

# %%
_TRAJ_B64 = """
{lines}
"""

# %%
raw = base64.b64decode(_TRAJ_B64.replace("\\n", "").encode("ascii"))
data = np.load(io.BytesIO(raw), allow_pickle=True)
states = torch.from_numpy(data["states"].astype(np.float32))
actions = torch.from_numpy(data["actions"].astype(np.float32))
masks = torch.from_numpy(data["masks"].astype(np.float32))
teacher = torch.from_numpy(data["teacher_idx"].astype(np.int64))
outcomes = torch.from_numpy(data["outcomes"].astype(np.float32))
teacher_pi = torch.from_numpy(data["teacher_pi"].astype(np.float32))
print("rows", states.shape[0], "device", DEVICE, flush=True)


class PolicyValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(STATE_DIM, H1)
        self.fc2 = nn.Linear(H1, H2)
        self.v_head = nn.Linear(H2, 1)
        self.p1 = nn.Linear(H2 + ACTION_DIM, PA)
        self.p2 = nn.Linear(PA, 1)

    def forward(self, state, acts):
        h = F.relu(self.fc1(state))
        h = F.relu(self.fc2(h))
        v = torch.tanh(self.v_head(h)).squeeze(-1)
        b, n_a, _ = acts.shape
        h_exp = h.unsqueeze(1).expand(-1, n_a, -1)
        z = torch.cat([h_exp, acts], dim=-1)
        logits = self.p2(F.relu(self.p1(z))).squeeze(-1)
        return v, logits


def soft_ce(logits, target_pi, masks_):
    logp = F.log_softmax(logits, dim=-1)
    pi = target_pi * masks_
    pi = pi / pi.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return -(pi * logp).sum(dim=-1).mean()


ds = TensorDataset(states, actions, masks, teacher, teacher_pi, outcomes)
n_val = max(1, int(0.1 * len(ds)))
n_train = len(ds) - n_val
train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(0))
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH)

model = PolicyValueNet().to(DEVICE)
for m in model.modules():
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight)
        nn.init.zeros_(m.bias)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

best_acc = -1.0
steps = 0
t0 = time.time()
for ep in range(1, EPOCHS + 1):
    model.train()
    tr_p = tr_v = 0.0
    n = 0
    for st, ac, mk, te, tpi, oc in train_loader:
        st, ac, mk, tpi, oc = (
            st.to(DEVICE),
            ac.to(DEVICE),
            mk.to(DEVICE),
            tpi.to(DEVICE),
            oc.to(DEVICE),
        )
        opt.zero_grad(set_to_none=True)
        v, logits = model(st, ac)
        logits = logits.masked_fill(mk < 0.5, -1e9)
        lp = soft_ce(logits, tpi, mk)
        lv = F.huber_loss(v, oc, delta=0.5)
        (lp + lv).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bs = st.size(0)
        tr_p += lp.item() * bs
        tr_v += lv.item() * bs
        n += bs
        steps += bs
    model.eval()
    vp = vv = 0.0
    correct = 0
    vn = 0
    with torch.no_grad():
        for st, ac, mk, te, tpi, oc in val_loader:
            st, ac, mk, te, tpi, oc = (
                st.to(DEVICE),
                ac.to(DEVICE),
                mk.to(DEVICE),
                te.to(DEVICE),
                tpi.to(DEVICE),
                oc.to(DEVICE),
            )
            v, logits = model(st, ac)
            logits = logits.masked_fill(mk < 0.5, -1e9)
            vp += soft_ce(logits, tpi, mk).item() * st.size(0)
            vv += F.huber_loss(v, oc, delta=0.5).item() * st.size(0)
            correct += (logits.argmax(-1) == te).sum().item()
            vn += st.size(0)
    acc = correct / max(vn, 1)
    best_acc = max(best_acc, acc)
    print(
        f"epoch {{ep}}/{{EPOCHS}} train_ce={{tr_p/max(n,1):.4f}} train_huber={{tr_v/max(n,1):.4f}} "
        f"val_ce={{vp/max(vn,1):.4f}} val_huber={{vv/max(vn,1):.4f}} acc={{acc:.3f}}",
        flush=True,
    )

sd = {{k: v.detach().cpu() for k, v in model.state_dict().items()}}
payload = {{
    "version": "az1",
    "state_dim": STATE_DIM,
    "action_dim": ACTION_DIM,
    "h1": H1,
    "h2": H2,
    "pa": PA,
    "trained_steps": steps,
    "meta": {{
        "epochs": EPOCHS,
        "rows": int(states.shape[0]),
        "best_val_acc": best_acc,
        "device": DEVICE,
        "wall_s": time.time() - t0,
        "phase": "C_lite_soft_pi",
        "trainer": "embedded_gpu",
        "soft_mix": "v3_combined",
    }},
    "W1": sd["fc1.weight"].tolist(),
    "b1": sd["fc1.bias"].tolist(),
    "W2": sd["fc2.weight"].tolist(),
    "b2": sd["fc2.bias"].tolist(),
    "Wv": sd["v_head.weight"].tolist(),
    "bv": sd["v_head.bias"].tolist(),
    "Wp1": sd["p1.weight"].tolist(),
    "bp1": sd["p1.bias"].tolist(),
    "Wp2": sd["p2.weight"].tolist(),
    "bp2": sd["p2.bias"].tolist(),
}}
outp = WORK / "policy_weights.json"
with open(outp, "w", encoding="utf-8") as f:
    json.dump(payload, f, separators=(",", ":"))
torch.save({{"model": model.state_dict()}}, WORK / "policy.pt")
print(
    "DONE",
    outp,
    "L1(W1)",
    sum(abs(x) for row in payload["W1"] for x in row),
    "best_acc",
    best_acc,
    flush=True,
)
'''

out_path.write_text(script, encoding="utf-8")
print(f"wrote {out_path} bytes={out_path.stat().st_size}")


if __name__ == "__main__":
    raise SystemExit(0)
