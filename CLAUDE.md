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
