# Installation

AI Toolkit needs an **NVIDIA GPU** with enough VRAM for the model you want to train. Apple Silicon and AMD (ROCm) support is experimental. You also need **git**.

This page installs the fork. To install upstream instead, use `https://github.com/ostris/ai-toolkit.git`.

## Option 1: AI Toolkit Manager (recommended)

The manager is built into the repo. It detects your hardware, installs the right PyTorch build, creates the Python environment, and downloads portable copies of Node.js and FFmpeg. Everything stays inside the `ai-toolkit` folder; nothing is installed system-wide.

```bash
git clone https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism.git ai-toolkit
cd ai-toolkit
```

Then start it with the script for your platform:

| Platform | Command |
|---|---|
| Windows | double-click `run_windows.bat` (or run it from a terminal) |
| Linux (x86_64 and ARM64, including DGX Spark) | `chmod +x run_linux.sh && ./run_linux.sh` |
| macOS (Apple Silicon, experimental) | `chmod +x run_mac.zsh && ./run_mac.zsh` |

On every launch the manager checks for updates and applies them, then opens the UI at `http://localhost:8675`. If you have changed files locally, the update is skipped with a warning; your changes are never overwritten.

### Manager commands

On headless servers, run the manager from a terminal:

| Command | What it does |
|---|---|
| `python -m manager install` | First-time setup. |
| `python -m manager update` | `git pull` (fast-forward only), then sync dependencies. Aborts if you have local changes. |
| `python -m manager launch` | Start the UI on port 8675. Add `--no-browser` to skip opening a browser. |
| `python -m manager doctor` | Diagnose problems. |
| `python -m manager check` | Report whether an update is available or dependencies are out of sync. |
| `python -m manager detect` | Show the detected hardware. |

`install`, `sync` and `update` accept `--cpu` (CPU-only PyTorch), `--dry-run` and `--force`.

### What the manager installs

- A virtual environment in `.venv/`. An existing `venv/` is reused. It uses `uv` when available.
- PyTorch 2.13 / torchvision 0.28 / torchaudio 2.11:
  - CUDA 13.0 wheels when your driver supports them, otherwise CUDA 12.6 (Blackwell GPUs need CUDA 13);
  - ROCm 7.1 for AMD (experimental);
  - the standard wheels on Mac.
- Optional speed-ups where supported: torchcodec, flash-attn, NATTEN (Linux), triton.
- Portable FFmpeg (`.ffmpeg/`), Node.js 20+ (`.node/`), uv (`.uv/`) and, on Windows, MinGit (`.mingit/`).

The manager's state is stored inside the venv, so deleting the venv resets it.

## Option 2: Manual installation

Requirements: Python 3.10 or newer (3.12 recommended) and git.

**Linux:**
```bash
git clone https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism.git ai-toolkit
cd ai-toolkit
python3 -m venv venv
source venv/bin/activate
pip3 install --no-cache-dir torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip3 install -r requirements.txt
```

**Windows:**
```bash
git clone https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism.git ai-toolkit
cd ai-toolkit
python -m venv venv
.\venv\Scripts\activate
pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

If you have trouble on Windows, the community [AI-Toolkit-Easy-Install](https://github.com/Tavris1/AI-Toolkit-Easy-Install) script installs upstream AI Toolkit.

To use the web UI after a manual install, install Node.js 20+ and see [Running the UI](Running-the-UI).

## Fork-specific extras

| Feature | Extra step |
|---|---|
| [OmniVoice](Speech-Models) | `pip install omnivoice==0.2.1 --no-deps` |
| [Identity Eval](Identity-Eval) | Its Python packages are in the requirements files. It also needs a manual SMPL-X download, and access to one gated Hugging Face model. |

## Hugging Face access

Some models (for example FLUX.1-dev) are gated. Accept the license on the model's Hugging Face page, then either run `hf auth login` or set **HF_TOKEN** on the UI's **Settings** page.
