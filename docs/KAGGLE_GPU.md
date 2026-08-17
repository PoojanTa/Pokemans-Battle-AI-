# Kaggle Auth & GPU

How to authenticate the Kaggle CLI/API for this repo, and when to use **Kaggle GPU** vs local/CPU for [pokemon-tcg-ai-battle](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle).

**Never put tokens, API keys, or `kaggle.json` contents in this file or in git.**

---

## Authentication (local)

Modern Kaggle CLI (`kaggle` ≥ 1.7 / 2.x) prefers an **API access token** (`KGAT_…`), not only legacy `kaggle.json`.

### Preferred: `~/.kaggle/access_token`

1. Create a token at [Kaggle Settings → API](https://www.kaggle.com/settings/api) → **Generate New Token**.
2. Save the raw token string (one line) to:

```text
C:\Users\<YOU>\.kaggle\access_token
```

On Linux/macOS: `~/.kaggle/access_token`.

3. No `kaggle.json` is required when this file is present.

### Alternatives

| Method | How |
|--------|-----|
| Env var | `KAGGLE_API_TOKEN=<token>` (PowerShell: `$env:KAGGLE_API_TOKEN = '…'`) |
| OAuth | `kaggle auth login` (browser flow) |
| Legacy | `~/.kaggle/kaggle.json` with `{"username":"…","key":"…"}` from **Create Legacy API Key** |

### Project venv

From the repo root:

```powershell
.\.venv\Scripts\Activate.ps1
pip install kaggle
kaggle --version
```

### Verify (safe)

```powershell
kaggle competitions list -p 1
kaggle competitions files pokemon-tcg-ai-battle
```

Do not print `access_token` / `kaggle.json` in logs or notebooks.

### Project `.env`

Optional local env file at repo root. Keep it empty of secrets in git; list `.env` in `.gitignore`. Prefer `~/.kaggle/access_token` over putting `KAGGLE_API_TOKEN` in `.env` unless you need it for a specific tool.

---

## Local vs Kaggle GPU vs submission CPU

| Where | Accelerator | Use for |
|-------|-------------|---------|
| **This machine** | CPU (unless you have a local GPU) | Engine smoke tests, `kaggle-environments` self-play, debugging agents, packaging `.tar.gz` |
| **Kaggle Notebook / Kernel** | GPU (P100/T4/etc. when selected) | Heavy training: RL, imitation learning, large self-play batches, neural net training |
| **Competition submission eval** | **CPU only** — **2 vCPUs**, **12.2 GiB RAM**, **11.8 GiB HDD** (Overview FAQ) | Inference only: your packaged agent must run under these limits |

Important:

- Training can use Kaggle GPU notebooks.
- The **ladder / validation episode does not provide a GPU**. Export CPU-friendly weights and keep the archive ≤ **197.7 MiB**.
- Local development with the shipped `cg` binaries does not require a GPU.

---

## Using a Kaggle GPU notebook

### UI (simplest)

1. Open [competition Code](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/code) → **New Notebook**.
2. **Settings** (or accelerator menu) → set **Accelerator** to **GPU**.
3. Add competition data via **Add Input** if needed (`pokemon-tcg-ai-battle`).
4. Train; save checkpoints with **Save Version** / write under `/kaggle/working/`.
5. Download artifacts and bake **CPU inference** into your submission `main.py` + weight files.

Weekly GPU quota applies on free Kaggle accounts; monitor remaining hours in account settings.

### CLI: pull / push kernels

With auth configured:

```powershell
# List your kernels
kaggle kernels list -m

# Pull an existing notebook
kaggle kernels pull <username>/<kernel-slug> -p .\notebooks\my_kernel

# After editing metadata + notebook locally, push
kaggle kernels push -p .\notebooks\my_kernel
```

Kernel folder typically needs:

- `kernel-metadata.json` (title, `id`, `language`, `kernel_type`, `is_private`, `enable_gpu`: `true`, competition/dataset sources)
- The `.ipynb` or `.py` source referenced by metadata

Enable GPU in metadata with `"enable_gpu": true` (and `"enable_internet": true` only if allowed and needed for installs). Prefer attaching the competition dataset rather than scraping.

### Competition data via CLI

```powershell
kaggle competitions download -c pokemon-tcg-ai-battle -p .\data
```

This workspace already has the Data download; re-download only when organizers update files.

---

## Suggested workflow for this challenge

1. **Local (CPU):** implement agent + deck; run `kaggle-environments` / direct `cg` battles.
2. **Kaggle GPU:** train policies / value nets when local CPU is too slow.
3. **Export:** convert to CPU inference (ONNX/TorchScript/numpy, quantized weights, etc.).
4. **Package:** flat `submission.tar.gz` with `main.py`, `deck.csv`, `cg/`, and model files under size/RAM limits.
5. **Submit** on Kaggle; validation episode is CPU self-play.

See also: `docs/LOCAL_SETUP.md` (venv, packaging), Overview [Submission Resources](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview).
