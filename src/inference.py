"""
THE live inference path: raw image + arbitrary xywh boxes -> 35-way probe
LOGITS. Imported by everything downstream (Gate 1, Gate 2, and any future
detector integration) and duplicated nowhere, same rule as src/crops.py and
src/feature_preprocessing.py.

Boxes are ARBITRARY pixel xywh -- no annotation id, no crop_id, no
manifest row required or looked up anywhere in this module.

Only the ESTABLISHED classifier config is implemented here:
siglip2_pooled__P2 (SigLIP2 MAP-attention-pool output, P2 preprocessing).
EVA is not wired in -- it's not part of the chosen config.

Pipeline, per box:
  1. crop_square_from_image (src/crops.py) at SIGLIP_RES=512, identity
     jitter (dx=dy=0, scale=1, flip=False, b=c=s=1.0) -- the view_idx==0
     convention. Constants (SIGLIP_NAME, SIGLIP_RES, SIGLIP_DIM) are
     IMPORTED from scripts/extract_features.py, never re-derived (see A1
     in the session record: SigLIP crops directly to 512 from the raw
     image, a single bilinear resample -- there is no 448 intermediate).
  2. bf16-autocast forward pass, model.forward_head(feats, pre_logits=True)
     for the MAP-pooled output -- identical call to extract_features.py.
  3. cast to fp16 IMMEDIATELY (mirrors cached on-disk storage precision,
     which the frozen P2 statistics were fit against) before any
     preprocessing touches the features.
  4. apply_preprocessing("P2", "siglip2_pooled", ...) from
     src/feature_preprocessing.py -- frozen train stats, never refit here.
  5. linear probe (checkpoint weight/bias) -> raw 35-way logits. NOT
     softmaxed, NOT scored -- tau (the prior-correction logit adjustment
     used downstream by src/emit.py) operates on raw logits, so an early
     softmax here would silently break it.

Degenerate/out-of-bounds boxes (A4): never crash. See clean_box().
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))

import timm  # noqa: E402
from PIL import Image  # noqa: E402

from src.crops import bbox_to_square, crop_square_from_image, CONTEXT_SCALE  # noqa: E402
from src.feature_preprocessing import apply_preprocessing  # noqa: E402
# imported, not re-derived (A1) -- exact constants/setup extract_features.py uses
from scripts.extract_features import SIGLIP_NAME, SIGLIP_RES, SIGLIP_DIM, setup_tf32  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_REAL_CLASSES = 34
BACKGROUND_LABEL = 34
N_CLASSES = 35

_model_cache = {}


def load_siglip_model(device=DEVICE):
    """Cached: loads once per (module, device). Same call as
    extract_features.py: timm.create_model(..., num_classes=0), eval(),
    mean/std from resolve_data_config (only mean/std are consumed --
    interpolation/crop_pct/crop_mode from resolve_data_config are NOT used,
    same as extract_features.py, which does its own square-crop geometry
    and plain bilinear resize instead of timm's transform)."""
    if device in _model_cache:
        return _model_cache[device]
    if device == "cuda":
        setup_tf32()
    model = timm.create_model(SIGLIP_NAME, pretrained=True, num_classes=0).eval().to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    _model_cache[device] = (model, mean, std)
    return _model_cache[device]


def load_probe_checkpoint(path):
    """Loads a gate_a_retrain.py-style checkpoint (.pt) into a plain dict
    of numpy weight/bias, ready for CPU matmul. weights_only=False matches
    gate_a_retrain.py's own checkpoint format (a dict with metadata, not a
    pure tensor blob)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    W = sd["weight"].numpy().astype(np.float32)  # (35, dim)
    b = sd["bias"].numpy().astype(np.float32)    # (35,)
    return dict(rep=ckpt["rep"], preproc=ckpt["preproc"], W=W, b=b,
                cfg_name=ckpt.get("cfg_name"))


def clean_box(x, y, w, h, img_w, img_h):
    """A4: never crash on a degenerate/out-of-bounds detector box.

    - degenerate: w<=0 or h<=0 BEFORE clamping (e.g. annotation 19903's
      known [120,0,2,1], h=0).
    - clamp: w,h each floored to >=1.0px. Never touches x,y (never clamps
      the center) -- src/crops.py already pads out-of-bounds regions with
      the gray fill, so a box near/past the image edge degrades to a
      mostly-padded crop rather than crashing or being silently moved.
    - tiny: max(w,h) < 2px AFTER clamping (catches both a naturally
      1-2px box and anything clamped up from <=0).
    - fully_outside: the (clamped) box has zero intersection with the
      image bounds -- crop_square_from_image's own degenerate-intersection
      guard still produces a valid (all-pad) crop, this just counts it.

    Returns (x, y, w_clamped, h_clamped, flags_dict).
    """
    degenerate = (w <= 0) or (h <= 0)
    w_c = max(float(w), 1.0)
    h_c = max(float(h), 1.0)
    tiny = max(w_c, h_c) < 2.0
    fully_outside = (x + w_c <= 0) or (y + h_c <= 0) or (x >= img_w) or (y >= img_h)
    return float(x), float(y), w_c, h_c, dict(
        degenerate=degenerate, tiny=tiny, fully_outside=fully_outside,
    )


def crop_many(image_and_boxes, output_size=SIGLIP_RES, context_scale=None):
    """image_and_boxes: sequence of (image_path, x, y, w, h) rows, in ANY
    order/grouping -- may repeat the same image_path many times. Groups by
    image_path internally so each distinct image is decoded exactly once
    (mirrors extract_features.py's decode-once-per-image design), but
    returns crops/flags in the SAME order as image_and_boxes, since
    callers need output aligned to their own row order.

    Returns (crops_uint8 (N, output_size, output_size, 3), flags (list of
    dicts from clean_box), decode_stats (dict, see below -- A6/A4
    reporting)).
    """
    cs = context_scale or CONTEXT_SCALE

    by_image = {}
    order = []
    for pos, (path, x, y, w, h) in enumerate(image_and_boxes):
        if path not in by_image:
            by_image[path] = []
            order.append(path)
        by_image[path].append((pos, x, y, w, h))

    n = len(image_and_boxes)
    crops = np.empty((n, output_size, output_size, 3), dtype=np.uint8)
    flags = [None] * n

    decode_s = 0.0
    crop_s = 0.0
    n_degenerate = n_tiny = n_fully_outside = 0

    for path in order:
        t0 = time.time()
        with Image.open(path) as im:
            im = im.convert("RGB")
            decode_s += time.time() - t0
            img_w, img_h = im.size
            for pos, x, y, w, h in by_image[path]:
                t1 = time.time()
                xc, yc, wc, hc, fl = clean_box(x, y, w, h, img_w, img_h)
                cx, cy, side = bbox_to_square((xc, yc, wc, hc), cs)
                # cast to float32 BEFORE rounding into pixel-integer canvas
                # geometry: build_crop_manifest.py computes this identically
                # in float64 then stores float32 (parquet column dtype),
                # and extract_features.py reads that stored float32 value
                # straight into crop_square_from_image. A .5-boundary case
                # (e.g. side=90*1.15) rounds differently in float64
                # (103.49999999999999 -> 103) vs the float32 round-trip
                # (103.5 exactly -> 104, Python round-half-to-even) -- a
                # 1px difference that matters proportionally for small
                # crops. Mirror the float32 round-trip so live inference
                # rounds pixel geometry identically to the cached path.
                cx, cy, side = np.float32(cx), np.float32(cy), np.float32(side)
                crop = crop_square_from_image(im, cx, cy, side, output_size=output_size)
                crop_s += time.time() - t1
                crops[pos] = crop
                flags[pos] = fl
                n_degenerate += fl["degenerate"]
                n_tiny += fl["tiny"]
                n_fully_outside += fl["fully_outside"]

    decode_stats = dict(
        n_images=len(order), n_boxes=n, decode_s=decode_s, crop_resize_s=crop_s,
        decode_s_per_image=(decode_s / len(order)) if order else 0.0,
        n_degenerate_boxes=n_degenerate, n_tiny_boxes=n_tiny,
        n_fully_outside_boxes=n_fully_outside,
    )
    return crops, flags, decode_stats


@torch.no_grad()
def extract_siglip_pooled_fp16(crops_uint8, batch_size, device=DEVICE):
    """crops_uint8: (N, H, W, 3) uint8 RGB. Runs the SigLIP2 forward pass
    in bf16 autocast (identical numerics path to extract_features.py's
    process_and_write), casts to fp16 IMMEDIATELY after the forward pass
    (A3 -- mirrors on-disk storage precision before P2 preprocessing ever
    sees the values). Returns (N, SIGLIP_DIM) float16 ndarray, CPU.

    batch_size is a REQUIRED explicit argument (no auto-probing) -- the
    GPU may be shared with other work."""
    model, mean, std = load_siglip_model(device)
    n = crops_uint8.shape[0]
    out = np.empty((n, SIGLIP_DIM), dtype=np.float16)
    autocast_enabled = (device == "cuda")
    for i in range(0, n, batch_size):
        chunk = crops_uint8[i:i + batch_size]
        x = torch.from_numpy(chunk).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - mean) / std
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=autocast_enabled):
            feats = model.forward_features(x)
            pooled = model.forward_head(feats, pre_logits=True)
        out[i:i + chunk.shape[0]] = pooled.to(torch.float16).cpu().numpy()
    return out


def logits_from_raw_fp16(raw_fp16, probe):
    """raw_fp16: (N, dim) float16 (or already-float32-but-fp16-rounded)
    ndarray. Applies frozen P2 preprocessing then the linear probe.
    Returns (N, 35) float32 RAW LOGITS -- no softmax, no scoring."""
    X = torch.from_numpy(raw_fp16.astype(np.float32))  # values already fp16-rounded (A3)
    Xp = apply_preprocessing(probe["preproc"], probe["rep"], X, device="cpu").numpy()
    return (Xp @ probe["W"].T + probe["b"][None, :]).astype(np.float32)


def run_inference_many(image_and_boxes, probe, batch_size=32, device=DEVICE):
    """Multi-image batched entry point (used by the gates): image_and_boxes
    is a sequence of (image_path, x, y, w, h) rows in any order/grouping.
    Returns (logits (N,35) float32, flags (list of dicts), timing dict).
    """
    t0 = time.time()
    crops, flags, decode_stats = crop_many(image_and_boxes)
    t1 = time.time()
    raw_fp16 = extract_siglip_pooled_fp16(crops, batch_size=batch_size, device=device)
    t2 = time.time()
    logits = logits_from_raw_fp16(raw_fp16, probe)
    t3 = time.time()
    timing = dict(
        batch_size=batch_size,
        crop_wall_s=t1 - t0, extract_wall_s=t2 - t1, probe_wall_s=t3 - t2,
        total_wall_s=t3 - t0,
        boxes_per_s_total=len(image_and_boxes) / (t3 - t0) if t3 > t0 else float("nan"),
        **decode_stats,
    )
    return logits, flags, timing


def run_inference(image_path, boxes_xywh, probe, batch_size=32, device=DEVICE):
    """THE required single-image interface: image_path (str) + a list of
    (x, y, w, h) absolute-pixel boxes, ARBITRARY -- no manifest lookup.
    Returns (logits (N,35) float32 raw logits, flags, timing)."""
    entries = [(image_path, x, y, w, h) for (x, y, w, h) in boxes_xywh]
    return run_inference_many(entries, probe, batch_size=batch_size, device=device)
