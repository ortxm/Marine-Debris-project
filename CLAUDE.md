# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- Python environment: conda env `cv` (Python 3.12.14) at `/opt/miniforge3/envs/cv`.
- **Never use `conda activate`.** Invoke the interpreter directly: `/opt/miniforge3/envs/cv/bin/python`. Install packages with `/opt/miniforge3/envs/cv/bin/python -m pip install ...`.
- GPU: single RTX 4090 (24GB), driver 580.173.02, CUDA 13.0. Container has no mounted volumes — everything lives on the overlay fs, so nothing outside `/root/project` persists across container rebuilds.
- torch/torchvision are installed from `https://download.pytorch.org/whl/cu130` (torch 2.13.0+cu130 / torchvision 0.28.0+cu130) to match the driver's CUDA 13.0. Installed stack also includes: timm, transformers, datasets, numpy, scipy, pillow, scikit-learn, pandas, matplotlib, tqdm, pyyaml.
- Verify the environment with:
  ```
  /opt/miniforge3/envs/cv/bin/python -c "import torch, timm; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0), timm.__version__)"
  ```

## Data

- `data/raw/` is **immutable** — treat it as read-only ground truth. Never edit, move, rename, or delete anything under it; write derived/processed data elsewhere (e.g. a `data/processed/` you create).
- `data/raw/train_dataset/train_dataset/` — 15,127 training images in `images/`, with COCO-style annotations in `train_label.json` (keys: `images`, `categories`, `annotations`; bbox-only, no segmentation masks). 34 categories covering marine/beach litter classes (e.g. `plastic_bottle`, `fishing_net_rope`, `cigarette_butt`, `metal_can`, `other`), 32,189 annotations total.
- `data/raw/test_dataset/prelim test set/` — 2,092 unlabeled test images. This is the **preliminary competition test set — do not touch it at all until the last possible moment.** It is meant to be inferred on exactly once, right before final submission. Never read, load, preprocess, or peek at it during development, and never use it to create train/val splits. All train/val splits must be carved out of `train_dataset` only.
- `data/` and `runs/` are gitignored, along with `*.pth` checkpoints — dataset files and trained weights should never be committed.

## Modeling constraint

- Backbones are **frozen** for training in this project — only train head/adapter layers on top of a frozen pretrained backbone (e.g. a frozen timm/transformers backbone with a trainable classification or detection head). Do not unfreeze backbone weights unless explicitly instructed otherwise.

## Git remote access — pull only, NEVER push

- This server holds an SSH key (`~/.ssh/marine_debris_readwrite`, alias `github.com-marine-debris-rw` in `~/.ssh/config`) that has **write** access to the GitHub remote. Its existence on disk is not authorization to use it for writes.
- Claude Code must **never** push to any remote, under any circumstances, and never run any command that publishes commits upstream — this includes but is not limited to `git push` (with or without `--force`), `git push --tags`, `git push --delete`, `git push --mirror`, creating/updating a remote branch via `git push origin HEAD:...`, `gh pr create`/`gh pr merge` flows that push, or any wrapper script that shells out to one of these.
- This restriction holds even if the user says "push it," "go ahead and push," or gives blanket autonomy elsewhere in a session — always stop and ask the user to run the push themselves, or explicitly re-confirm in-session that they want *you* to run the exact push command (name the branch and remote back to them before running it). A prior general approval to push does not carry over to a new session or a different branch/commit.
- Freely do local, reversible work: commit locally, create/switch/rename local branches, `git fetch`, `git pull`, `git log`, inspect diffs, etc. None of that touches the upstream remote.
- If a task seems to require a push (opening a PR, syncing a branch upstream, triggering CI), stop and hand the exact command back to the user to run manually rather than executing it yourself.
