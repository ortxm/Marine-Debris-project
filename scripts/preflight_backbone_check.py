"""
One-off pre-flight check: download EVA-02-L/14 and SigLIP2-So400m, run a
single forward pass on one manifest crop each at each model's OWN native
resolution (rendered directly from the raw image via crops.output_size,
never resize-after-resize), and report shapes/stats. Not part of the
extraction pipeline.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

os.environ.setdefault("HF_HOME", "/root/project/hf_cache")

import time
import numpy as np
import pandas as pd
import torch
import timm

from src.crops import crop_square_to_tensor

IMAGES_DIR = "/root/project/data/raw/train_dataset/train_dataset/images"

MODELS = [
    ("eva02_large_patch14_448.mim_m38m_ft_in22k", 448),
    ("vit_so400m_patch16_siglip_512.v2_webli", 512),
]


def get_manifest_row():
    df = pd.read_parquet("/root/project/configs/crop_manifest.parquet")
    row = df[(df["kind"] == "foreground") & (df["is_center_view"])].iloc[0]
    return row


def render_crop(row, output_size):
    image_path = os.path.join(IMAGES_DIR, row["source_filename"])
    arr = crop_square_to_tensor(
        image_path,
        cx=row["square_cx"], cy=row["square_cy"], side=row["square_side"],
        output_size=output_size,
    )
    return arr  # uint8 HWC RGB


def main():
    row = get_manifest_row()
    print(f"Using manifest crop: {row['view_id']} ({row['category_name']}) "
          f"from {row['source_filename']} ({row['image_width']}x{row['image_height']})")
    print(f"HF_HOME = {os.environ.get('HF_HOME')}")
    print()

    device = torch.device("cuda")

    for model_name, native_res in MODELS:
        print("=" * 100)
        print(f"MODEL: {model_name}")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        t0 = time.time()
        model = timm.create_model(model_name, pretrained=True, num_classes=0)
        model.eval().to(device)
        load_s = time.time() - t0

        cfg = timm.data.resolve_data_config({}, model=model)
        mean, std = cfg["mean"], cfg["std"]
        input_size = cfg["input_size"]
        print(f"  native input_size (from pretrained_cfg): {input_size}")
        print(f"  normalization mean: {mean}")
        print(f"  normalization std:  {std}")
        assert input_size[-1] == native_res, (
            f"expected native res {native_res}, cfg says {input_size}"
        )

        arr = render_crop(row, output_size=native_res)
        img_t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        mean_t = torch.tensor(mean).view(3, 1, 1)
        std_t = torch.tensor(std).view(3, 1, 1)
        img_t = (img_t - mean_t) / std_t
        img_t = img_t.unsqueeze(0).to(device)
        print(f"  input tensor shape: {tuple(img_t.shape)}")

        num_prefix = getattr(model, "num_prefix_tokens", 0)
        has_cls = num_prefix > 0

        with torch.no_grad():
            t1 = time.time()
            feats = model.forward_features(img_t)
            torch.cuda.synchronize()
            fwd_s = time.time() - t1

        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        print(f"  num_prefix_tokens (CLS-like tokens): {num_prefix}")
        print(f"  forward_features output shape: {tuple(feats.shape)}")

        if has_cls:
            cls_tok = feats[:, :num_prefix, :]
            patch_tok = feats[:, num_prefix:, :]
            print(f"  CLS token(s) shape:   {tuple(cls_tok.shape)}")
            print(f"  patch tokens shape:   {tuple(patch_tok.shape)}")
            embed_dim = cls_tok.shape[-1]
        else:
            # SigLIP: no CLS token. forward_features returns patch tokens only;
            # pooled embedding comes from the separate attention-pool head.
            patch_tok = feats
            print(f"  CLS token(s): N/A (SigLIP has no CLS token, uses MAP attention-pool head)")
            print(f"  patch tokens shape:   {tuple(patch_tok.shape)}")
            with torch.no_grad():
                pooled = model.forward_head(feats, pre_logits=True)
            print(f"  MAP-pooled embedding shape: {tuple(pooled.shape)}")
            embed_dim = pooled.shape[-1]

        print(f"  embedding dim: {embed_dim}")
        print(f"  model load time: {load_s:.2f}s | forward pass time: {fwd_s:.3f}s")
        print(f"  peak VRAM (this model): {peak_vram_mb:.1f} MB")

        del model, feats
        torch.cuda.empty_cache()
        print()


if __name__ == "__main__":
    main()
