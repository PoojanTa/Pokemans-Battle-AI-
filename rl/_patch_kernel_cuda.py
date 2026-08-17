from pathlib import Path

p = Path("notebooks/alphazero_train/alphazero_train.py")
t = p.read_text(encoding="utf-8")
needle = 'DEVICE = "cuda" if torch.cuda.is_available() else "cpu"\nEPOCHS'
insert = '''DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Kaggle GPU images may ship torch builds that lack sm_60 (P100) kernels.
if DEVICE == "cuda":
    try:
        torch.zeros(1, device="cuda")
    except Exception as e:
        print("CUDA unusable, falling back to CPU:", e, flush=True)
        DEVICE = "cpu"
EPOCHS'''
if needle not in t:
    raise SystemExit("needle not found")
if "CUDA unusable" in t:
    print("already patched")
else:
    p.write_text(t.replace(needle, insert, 1), encoding="utf-8")
    print("patched ok", p.stat().st_size)
