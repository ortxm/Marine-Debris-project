"""
Frozen-backbone feature extraction over the crop manifest, for both
EVA-02-L/14 and SigLIP2-So400m in a single pass over the dataset.

Decode-once-per-image: the dataset groups manifest rows by source image,
opens each raw image exactly once, and stamps out every view for that
image at BOTH backbones' native resolutions from that single decode
(src.crops.crop_square_from_image). The two backbones' forward passes run
back-to-back per accumulated GPU batch, so the (expensive) JPEG-decode
pass over the 15,127 source images happens exactly once, not once per
backbone.

Compute precision: both backbones' forward passes run under
torch.autocast(device_type="cuda", dtype=torch.bfloat16) -- bf16 for its
exponent range (matches fp32's dynamic range, avoids the overflow risk
fp16 has mid-network). Outputs are cast down to float16 only at the very
end, right before writing to disk -- fp16 for storage (mantissa
precision is plenty once you're just storing a finished embedding, and it
halves disk/IO vs fp32). These are deliberately different dtypes for
different reasons; do not collapse them to one.

Outputs (under --out-dir):
  features_eva02_pooled.npy      (N, 1024) float16 -- CLS token (prefix
                                  token 0 of forward_features; NOT timm's
                                  forward_head, which defaults to avg-pool
                                  for this checkpoint's head config)
  features_eva02_meanpool.npy    (N, 1024) float16 -- mean over the 1024
                                  patch tokens (CLS excluded)
  features_siglip2_pooled.npy    (N, 1152) float16 -- MAP (attention-pool)
                                  head output via forward_head(pre_logits=True);
                                  SigLIP has no CLS token
  features_siglip2_meanpool.npy  (N, 1152) float16 -- mean over the 1024
                                  patch tokens (no prefix tokens to exclude)
  features_index.parquet         row i of the four .npy arrays above <->
                                  row i of this table (view_id, crop_id,
                                  kind, split, image_id, category_id,
                                  category_name, source_filename). The
                                  pooling mechanism used for each
                                  backbone's "pooled" column is recorded in
                                  this file's parquet schema metadata.
"""
import os
import sys
import time
import argparse
import threading
import subprocess

import numpy as np
import pandas as pd
import torch
import timm
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("HF_HOME", "/root/project/hf_cache")

from src.crops import crop_square_from_image  # noqa: E402

IMAGES_DIR = "/root/project/data/raw/train_dataset/train_dataset/images"
MANIFEST_PATH = "/root/project/configs/crop_manifest.parquet"

EVA_NAME = "eva02_large_patch14_448.mim_m38m_ft_in22k"
EVA_RES = 448
EVA_DIM = 1024

SIGLIP_NAME = "vit_so400m_patch16_siglip_512.v2_webli"
SIGLIP_RES = 512
SIGLIP_DIM = 1152

STORE_DTYPE = np.float16

META_COLS = ["view_id", "crop_id", "kind", "split", "image_id",
             "category_id", "category_name"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_tf32():
    """Report current TF32 state and force it on. torch 2.13 exposes both
    the legacy allow_tf32 bools (kept for back-compat) and the newer
    fp32_precision string enum ("ieee"/"tf32"/...); setting allow_tf32=True
    on cuda.matmul does alias fp32_precision on that module, but empirically
    it does NOT propagate to cudnn.fp32_precision even when cudnn.allow_tf32
    is already True -- so set fp32_precision explicitly on both rather than
    relying on the bool alias."""
    before = {
        "matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul.fp32_precision": torch.backends.cuda.matmul.fp32_precision,
        "cudnn.fp32_precision": torch.backends.cudnn.fp32_precision,
    }
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.fp32_precision = "tf32"
    after = {
        "matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul.fp32_precision": torch.backends.cuda.matmul.fp32_precision,
        "cudnn.fp32_precision": torch.backends.cudnn.fp32_precision,
    }
    log(f"TF32 before: {before}")
    log(f"TF32 after:  {after}")


# ---------------------------------------------------------------- dataset --

class ImageGroupDataset(Dataset):
    """One item == one source image. Decodes once, returns every view's
    crop for that image at both backbones' native resolutions."""

    def __init__(self, df, image_keys, pos_by_image, decode_counter=None):
        self.df = df
        self.image_keys = image_keys
        self.pos_by_image = pos_by_image
        self.decode_counter = decode_counter  # only meaningful with num_workers=0

    def __len__(self):
        return len(self.image_keys)

    def __getitem__(self, idx):
        key = self.image_keys[idx]
        rows = self.df.iloc[self.pos_by_image[key]]
        path = os.path.join(IMAGES_DIR, key)

        with Image.open(path) as im:
            im = im.convert("RGB")
            if self.decode_counter is not None:
                self.decode_counter[0] += 1
            eva_list, siglip_list = [], []
            for r in rows.itertuples(index=False):
                eva_list.append(crop_square_from_image(
                    im, r.square_cx, r.square_cy, r.square_side,
                    flip=bool(r.jitter_flip),
                    brightness=float(r.jitter_brightness),
                    contrast=float(r.jitter_contrast),
                    saturation=float(r.jitter_saturation),
                    output_size=EVA_RES,
                ))
                siglip_list.append(crop_square_from_image(
                    im, r.square_cx, r.square_cy, r.square_side,
                    flip=bool(r.jitter_flip),
                    brightness=float(r.jitter_brightness),
                    contrast=float(r.jitter_contrast),
                    saturation=float(r.jitter_saturation),
                    output_size=SIGLIP_RES,
                ))

        meta = rows[META_COLS].copy()
        meta["source_filename"] = key
        return {
            "eva": np.stack(eva_list, axis=0),
            "siglip": np.stack(siglip_list, axis=0),
            "meta": meta,
        }


def collate(batch):
    eva = np.concatenate([b["eva"] for b in batch], axis=0)
    siglip = np.concatenate([b["siglip"] for b in batch], axis=0)
    meta = pd.concat([b["meta"] for b in batch], axis=0, ignore_index=True)
    return {"eva": torch.from_numpy(eva), "siglip": torch.from_numpy(siglip), "meta": meta}


def build_index(df):
    df = df.reset_index(drop=True)
    image_order = df["source_filename"].drop_duplicates().tolist()
    pos_by_image = {key: sub.index.to_numpy()
                    for key, sub in df.groupby("source_filename", sort=False)}
    return df, image_order, pos_by_image


# ------------------------------------------------------------- GPU utils --

class GpuUtilMonitor:
    def __init__(self, interval=1.0):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu",
                     "--format=csv,noheader,nounits"], timeout=2,
                ).decode().strip().splitlines()[0]
                self.samples.append(float(out))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def mean(self):
        return float(np.mean(self.samples)) if self.samples else float("nan")


def probe_batch_size(eva_model, siglip_model, device, spare_mib=4096.0):
    """Uses RESERVED memory (not allocated) as the fit criterion: allocated
    only counts live tensors and undercounts the caching allocator's actual
    footprint, which is what actually triggers OOM under fragmentation.
    Backs off one candidate below the last that fit, as extra margin
    against fragmentation carried over from probing many different shapes
    in the same process. Forward passes run under the same bf16 autocast
    as the real pipeline, since that's what actually determines activation
    memory here."""
    total_mib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    budget_bytes = (total_mib - spare_mib) * (1024 ** 2)
    log(f"probing batch size (bf16 autocast): {total_mib:.0f} MiB total, "
        f"{spare_mib:.0f} MiB spare target -> budget {budget_bytes / 1024**2:.0f} MiB")

    def probe_one(b):
        """Returns peak reserved bytes for batch b, or None on OOM."""
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            xe = torch.randn(b, 3, EVA_RES, EVA_RES, device=device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = eva_model.forward_features(xe)
            peak_e = torch.cuda.max_memory_reserved()
            del xe
            torch.cuda.empty_cache()

            torch.cuda.reset_peak_memory_stats()
            xs = torch.randn(b, 3, SIGLIP_RES, SIGLIP_RES, device=device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                fs = siglip_model.forward_features(xs)
                _ = siglip_model.forward_head(fs, pre_logits=True)
            peak_s = torch.cuda.max_memory_reserved()
            del xs, fs
            torch.cuda.empty_cache()

            peak = max(peak_e, peak_s)
            log(f"  batch {b:5d}: reserved(eva)={peak_e/1024**2:.0f} MiB "
                f"reserved(siglip)={peak_s/1024**2:.0f} MiB")
            return peak
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log(f"  batch {b:5d}: OOM")
            return None

    candidates = [32, 64, 96, 128, 192, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048]
    lo, lo_peak, hi = candidates[0], None, None
    for b in candidates:
        peak = probe_one(b)
        if peak is not None and peak <= budget_bytes:
            lo, lo_peak = b, peak
        else:
            hi = b
            break

    # binary-search refine between the largest fitting coarse candidate (lo)
    # and the smallest failing one (hi), to land close to the requested
    # spare margin instead of the coarse doubling steps
    if hi is not None:
        while hi - lo > 8:
            mid = ((lo + hi) // 2 // 8) * 8
            if mid <= lo:
                break
            peak = probe_one(mid)
            if peak is not None and peak <= budget_bytes:
                lo, lo_peak = mid, peak
            else:
                hi = mid

    # back off 10% from the binary-search boundary as margin against
    # fragmentation carried over from probing many different shapes in the
    # same process (the real run only ever allocates ONE shape, repeatedly,
    # so it won't fragment the way this multi-shape probe does)
    best = max(candidates[0], (int(lo * 0.9) // 8) * 8)
    best_peak_mib = lo_peak / 1024 ** 2 if lo_peak is not None else None

    torch.cuda.empty_cache()  # drop the fragmented multi-shape cache before the real run
    log(f"chosen batch size: {best} (largest safely-probed batch was {lo} at "
        f"~{best_peak_mib:.0f} MiB reserved; backed off 10% for fragmentation margin)")
    return best


# -------------------------------------------------------------- pipeline --

def run(mode, out_dir, num_workers, batch_size_override, min_views=None):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda")
    setup_tf32()

    log("loading manifest")
    df_full = pd.read_parquet(MANIFEST_PATH)
    df, image_order, pos_by_image = build_index(df_full)

    if mode == "verify":
        cum, keys = 0, []
        for key in image_order:
            keys.append(key)
            cum += len(pos_by_image[key])
            if cum >= (min_views or 500):
                break
        image_order = keys
        log(f"verify mode: {len(image_order)} images -> {cum} views")

    n_total = sum(len(pos_by_image[k]) for k in image_order)

    log(f"loading models: {EVA_NAME} / {SIGLIP_NAME}")
    eva_model = timm.create_model(EVA_NAME, pretrained=True, num_classes=0).eval().to(device)
    siglip_model = timm.create_model(SIGLIP_NAME, pretrained=True, num_classes=0).eval().to(device)

    eva_cfg = timm.data.resolve_data_config({}, model=eva_model)
    siglip_cfg = timm.data.resolve_data_config({}, model=siglip_model)
    eva_mean = torch.tensor(eva_cfg["mean"], device=device).view(1, 3, 1, 1)
    eva_std = torch.tensor(eva_cfg["std"], device=device).view(1, 3, 1, 1)
    siglip_mean = torch.tensor(siglip_cfg["mean"], device=device).view(1, 3, 1, 1)
    siglip_std = torch.tensor(siglip_cfg["std"], device=device).view(1, 3, 1, 1)

    if batch_size_override:
        gpu_batch = batch_size_override
        log(f"using user-specified batch size: {gpu_batch}")
    else:
        gpu_batch = probe_batch_size(eva_model, siglip_model, device)
    gpu_batch = min(gpu_batch, max(n_total, 1))

    decode_counter = [0] if (mode == "verify" and num_workers == 0) else None
    dataset = ImageGroupDataset(df, image_order, pos_by_image, decode_counter=decode_counter)
    loader = DataLoader(
        dataset, batch_size=2, shuffle=False, num_workers=num_workers,
        collate_fn=collate, pin_memory=False,
        persistent_workers=(num_workers > 0),
    )

    eva_pooled_path = os.path.join(out_dir, "features_eva02_pooled.npy")
    eva_meanpool_path = os.path.join(out_dir, "features_eva02_meanpool.npy")
    siglip_pooled_path = os.path.join(out_dir, "features_siglip2_pooled.npy")
    siglip_meanpool_path = os.path.join(out_dir, "features_siglip2_meanpool.npy")

    eva_pooled_mm = np.lib.format.open_memmap(eva_pooled_path, mode="w+", dtype=STORE_DTYPE, shape=(n_total, EVA_DIM))
    eva_meanpool_mm = np.lib.format.open_memmap(eva_meanpool_path, mode="w+", dtype=STORE_DTYPE, shape=(n_total, EVA_DIM))
    siglip_pooled_mm = np.lib.format.open_memmap(siglip_pooled_path, mode="w+", dtype=STORE_DTYPE, shape=(n_total, SIGLIP_DIM))
    siglip_meanpool_mm = np.lib.format.open_memmap(siglip_meanpool_path, mode="w+", dtype=STORE_DTYPE, shape=(n_total, SIGLIP_DIM))

    eva_peak = [0]
    siglip_peak = [0]
    eva_norm_sum, eva_norm_sumsq, eva_norm_n = 0.0, 0.0, 0
    siglip_norm_sum, siglip_norm_sumsq, siglip_norm_n = 0.0, 0.0, 0

    def process_and_write(eva_u8, siglip_u8, write_ptr):
        nonlocal eva_norm_sum, eva_norm_sumsq, eva_norm_n
        nonlocal siglip_norm_sum, siglip_norm_sumsq, siglip_norm_n
        n = eva_u8.shape[0]

        torch.cuda.reset_peak_memory_stats()
        x = eva_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - eva_mean) / eva_std
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feats = eva_model.forward_features(x)
            pooled = feats[:, 0, :]
            meanpool = feats[:, 1:, :].mean(dim=1)
        # norm stats computed in fp32, from the compute-precision tensor,
        # BEFORE the fp16 storage cast below
        norms = pooled.float().norm(dim=1).cpu().numpy()
        eva_norm_sum += norms.sum(); eva_norm_sumsq += (norms ** 2).sum(); eva_norm_n += n
        # fp16 cast happens only here, at write time -- not during compute
        eva_pooled_mm[write_ptr:write_ptr + n] = pooled.to(torch.float16).cpu().numpy()
        eva_meanpool_mm[write_ptr:write_ptr + n] = meanpool.to(torch.float16).cpu().numpy()
        eva_peak[0] = max(eva_peak[0], torch.cuda.max_memory_allocated())
        del x, feats, pooled, meanpool

        torch.cuda.reset_peak_memory_stats()
        x2 = siglip_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        x2 = (x2 - siglip_mean) / siglip_std
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feats2 = siglip_model.forward_features(x2)
            pooled2 = siglip_model.forward_head(feats2, pre_logits=True)
            meanpool2 = feats2.mean(dim=1)
        norms2 = pooled2.float().norm(dim=1).cpu().numpy()
        siglip_norm_sum += norms2.sum(); siglip_norm_sumsq += (norms2 ** 2).sum(); siglip_norm_n += n
        siglip_pooled_mm[write_ptr:write_ptr + n] = pooled2.to(torch.float16).cpu().numpy()
        siglip_meanpool_mm[write_ptr:write_ptr + n] = meanpool2.to(torch.float16).cpu().numpy()
        siglip_peak[0] = max(siglip_peak[0], torch.cuda.max_memory_allocated())
        del x2, feats2, pooled2, meanpool2

    monitor = GpuUtilMonitor(interval=1.0)
    monitor.start()
    t_start = time.time()

    pending_eva, pending_siglip, pending_meta, pending_n = [], [], [], 0
    write_ptr = 0
    meta_out_chunks = []
    n_seen = 0
    log_every = max(1, n_total // 20)
    next_log = log_every

    for batch in loader:
        pending_eva.append(batch["eva"])
        pending_siglip.append(batch["siglip"])
        pending_meta.append(batch["meta"])
        pending_n += batch["eva"].shape[0]

        while pending_n >= gpu_batch:
            eva_cat = torch.cat(pending_eva, dim=0)
            siglip_cat = torch.cat(pending_siglip, dim=0)
            meta_cat = pd.concat(pending_meta, ignore_index=True)

            eva_take, eva_rest = eva_cat[:gpu_batch], eva_cat[gpu_batch:]
            siglip_take, siglip_rest = siglip_cat[:gpu_batch], siglip_cat[gpu_batch:]
            meta_take = meta_cat.iloc[:gpu_batch].reset_index(drop=True)
            meta_rest = meta_cat.iloc[gpu_batch:].reset_index(drop=True)

            process_and_write(eva_take, siglip_take, write_ptr)
            meta_out_chunks.append(meta_take)
            write_ptr += eva_take.shape[0]
            n_seen += eva_take.shape[0]

            pending_eva = [eva_rest] if eva_rest.shape[0] > 0 else []
            pending_siglip = [siglip_rest] if siglip_rest.shape[0] > 0 else []
            pending_meta = [meta_rest] if len(meta_rest) > 0 else []
            pending_n = eva_rest.shape[0]

            if n_seen >= next_log:
                elapsed = time.time() - t_start
                rate = n_seen / elapsed
                log(f"  {n_seen}/{n_total} views ({100*n_seen/n_total:.1f}%) "
                    f"elapsed={elapsed:.0f}s rate={rate:.1f} views/s "
                    f"gpu_util_mean_so_far={monitor.mean():.0f}%")
                next_log += log_every

    if pending_n > 0:
        eva_cat = torch.cat(pending_eva, dim=0)
        siglip_cat = torch.cat(pending_siglip, dim=0)
        meta_cat = pd.concat(pending_meta, ignore_index=True)
        process_and_write(eva_cat, siglip_cat, write_ptr)
        meta_out_chunks.append(meta_cat)
        write_ptr += eva_cat.shape[0]
        n_seen += eva_cat.shape[0]

    monitor.stop()
    elapsed_total = time.time() - t_start
    assert write_ptr == n_total, f"write_ptr={write_ptr} != n_total={n_total}"

    eva_pooled_mm.flush(); eva_meanpool_mm.flush()
    siglip_pooled_mm.flush(); siglip_meanpool_mm.flush()

    index_df = pd.concat(meta_out_chunks, ignore_index=True)
    assert len(index_df) == n_total
    index_path = os.path.join(out_dir, "features_index.parquet")
    table = pa.Table.from_pandas(index_df, preserve_index=False)
    custom_meta = {
        b"eva02_model": EVA_NAME.encode(),
        b"eva02_native_resolution": str(EVA_RES).encode(),
        b"eva02_embed_dim": str(EVA_DIM).encode(),
        b"eva02_pooled_mechanism": b"cls_token: raw prefix token 0 of forward_features "
                                    b"(NOT timm forward_head, whose default head config "
                                    b"for this checkpoint is avg-pool, not CLS)",
        b"eva02_meanpool_mechanism": b"mean over the 1024 patch tokens, CLS/prefix token excluded",
        b"siglip2_model": SIGLIP_NAME.encode(),
        b"siglip2_native_resolution": str(SIGLIP_RES).encode(),
        b"siglip2_embed_dim": str(SIGLIP_DIM).encode(),
        b"siglip2_pooled_mechanism": b"map_attention_pool: model.forward_head(feats, pre_logits=True), "
                                       b"the pretrained MAP (multihead attention pooling) head; "
                                       b"SigLIP2 has no CLS token",
        b"siglip2_meanpool_mechanism": b"mean over the 1024 patch tokens (no prefix tokens present)",
        b"gpu_batch_size": str(gpu_batch).encode(),
    }
    existing = table.schema.metadata or {}
    table = table.replace_schema_metadata({**existing, **custom_meta})
    pq.write_table(table, index_path)

    def stats(s, ssq, n):
        mean = s / n
        var = max(0.0, ssq / n - mean ** 2)
        return mean, var ** 0.5

    eva_norm_mean, eva_norm_std = stats(eva_norm_sum, eva_norm_sumsq, eva_norm_n)
    siglip_norm_mean, siglip_norm_std = stats(siglip_norm_sum, siglip_norm_sumsq, siglip_norm_n)

    log("=" * 100)
    log(f"DONE mode={mode} n_views={n_total} gpu_batch={gpu_batch} num_workers={num_workers}")
    log(f"wall clock: {elapsed_total:.1f}s ({n_total/elapsed_total:.1f} views/s combined both backbones)")
    log(f"mean GPU utilization: {monitor.mean():.1f}%  (n_samples={len(monitor.samples)})")
    log(f"EVA-02   peak VRAM: {eva_peak[0]/1024**2:.1f} MiB | pooled-norm mean/std: {eva_norm_mean:.3f} / {eva_norm_std:.3f}")
    log(f"SigLIP2  peak VRAM: {siglip_peak[0]/1024**2:.1f} MiB | pooled-norm mean/std: {siglip_norm_mean:.3f} / {siglip_norm_std:.3f}")
    log(f"outputs written to: {out_dir}")

    if decode_counter is not None:
        log(f"decode-once check: Image.open() calls={decode_counter[0]} vs unique images touched={len(image_order)} "
            f"-> {'OK' if decode_counter[0] == len(image_order) else 'MISMATCH'}")

    return {
        "n_total": n_total, "gpu_batch": gpu_batch, "elapsed_total": elapsed_total,
        "gpu_util_mean": monitor.mean(),
        "eva_peak_mib": eva_peak[0] / 1024 ** 2, "siglip_peak_mib": siglip_peak[0] / 1024 ** 2,
        "eva_norm_mean": eva_norm_mean, "eva_norm_std": eva_norm_std,
        "siglip_norm_mean": siglip_norm_mean, "siglip_norm_std": siglip_norm_std,
        "decode_calls": decode_counter[0] if decode_counter is not None else None,
        "unique_images": len(image_order),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "full"], default="verify")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--num-workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--min-views", type=int, default=500)
    args = ap.parse_args()

    default_out = "/root/project/data/processed/features_verify" if args.mode == "verify" \
        else "/root/project/data/processed/features"
    out_dir = args.out_dir or default_out

    # verify mode forces num_workers=0 so the decode-count instrumentation
    # (a plain python counter) is valid -- worker subprocesses wouldn't
    # share it with the main process.
    num_workers = 0 if args.mode == "verify" else args.num_workers

    run(args.mode, out_dir, num_workers, args.batch_size, min_views=args.min_views)
