"""
Dataset profile, part 2 - closes four gaps left by scripts/profile_dataset.py:
relative (letterbox-aware) box size, full-dataset (not sampled) duplicate/burst
detection, resolution-bucket class-prior analysis, and a visual GT box audit.

Read-only against data/raw/. Writes only to docs/dataset-profile-2.md,
docs/dataset-profile-2.json, and docs/audit/*.jpg. Never touches
docs/dataset-profile.md/.json from the first pass.

Usage:
  python profile_dataset_2.py                 # full run, all steps
  python profile_dataset_2.py --steps 1,5      # only steps 1 and 5 (fast, no image I/O)
  python profile_dataset_2.py --scan-limit 500  # smoke-test step 2's scan on a subset
"""

import argparse
import colorsys
import io
import json
import math
import os
import pickle
import random
import time
from collections import Counter, defaultdict, deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL.ExifTags import GPSTAGS
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT, "data", "raw", "train_dataset", "train_dataset")
LABEL_PATH = os.path.join(TRAIN_DIR, "train_label.json")
IMAGES_DIR = os.path.join(TRAIN_DIR, "images")
DOCS_DIR = os.path.join(ROOT, "docs")
AUDIT_DIR = os.path.join(DOCS_DIR, "audit")
SCRATCH_CACHE = "/tmp/claude-0/-root-project/341b217e-f53e-415f-b39f-009684321863/scratchpad/profile2_scan_cache.pkl"

FONT_PATH = "/opt/miniforge3/envs/cv/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"

RNG_SEED = 42
LETTERBOX_SIZES = [448, 672, 784, 1024]
MIN_SIDE_THRESHOLDS = [8, 16, 32]
FLAG_SIZE = 672
FLAG_MIN_SIDE = 16
FLAG_LOSS_PCT = 5.0
PHASH_THRESHOLDS = [5, 8, 10, 12]
OVERLAP_PHASH_THRESHOLD = 10
BURST_GAPS = [60, 300]
GPS_CLUSTER_METERS = 100
BIAS_CLASSES = {"anthropogenic_fragment", "foam_buoy_float"}
CAP_THRESHOLDS = [20, 33, 50]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def percentiles(values, ps=(5, 25, 50, 75, 95)):
    if not values:
        return {f"p{p}": None for p in ps}
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{p}": float(np.percentile(arr, p)) for p in ps}


def load_data():
    with open(LABEL_PATH) as f:
        data = json.load(f)
    images_by_id = {img["id"]: img for img in data["images"]}
    categories = sorted(data["categories"], key=lambda c: c["id"])
    id_to_name = {c["id"]: c["name"] for c in categories}
    anns_by_image = defaultdict(list)
    for a in data["annotations"]:
        anns_by_image[a["image_id"]].append(a)
    return data, images_by_id, categories, id_to_name, anns_by_image


# ---------------------------------------------------------------------------
# Step 1: relative box size + letterbox simulation
# ---------------------------------------------------------------------------

def step1_relative_size(data, id_to_name, images_by_id):
    log("=== Step 1: relative box size + letterbox simulation ===")
    img_w = []
    img_h = []
    bw = []
    bh = []
    cat = []
    for a in data["annotations"]:
        img = images_by_id[a["image_id"]]
        _, _, w, h = a["bbox"]
        img_w.append(img["width"])
        img_h.append(img["height"])
        bw.append(w)
        bh.append(h)
        cat.append(a["category_id"])

    img_w = np.array(img_w, dtype=np.float64)
    img_h = np.array(img_h, dtype=np.float64)
    bw = np.array(bw, dtype=np.float64)
    bh = np.array(bh, dtype=np.float64)
    cat = np.array(cat)

    r = np.sqrt(bw * bh) / np.sqrt(img_w * img_h)
    assert np.all((r > 0) & (r <= 1.0001)), "r must be in (0,1]"

    overall_r = percentiles(r.tolist())
    log(f"Overall r percentiles: {overall_r}")

    per_class_r = {}
    for cid in sorted(id_to_name):
        mask = cat == cid
        per_class_r[id_to_name[cid]] = percentiles(r[mask].tolist()) if mask.any() else None

    letterbox = {}
    flagged_classes = []
    for S in LETTERBOX_SIZES:
        scale = S / np.maximum(img_w, img_h)
        min_side_scaled = np.minimum(bw, bh) * scale
        assert np.all(min_side_scaled <= S + 1e-6)

        overall_stats = percentiles(min_side_scaled.tolist(), ps=(5, 25, 50))
        thresh_counts = {}
        for t in MIN_SIDE_THRESHOLDS:
            n = int(np.sum(min_side_scaled < t))
            thresh_counts[f"under_{t}px"] = {"count": n, "pct": pct(n, len(min_side_scaled))}

        per_class = {}
        for cid in sorted(id_to_name):
            mask = cat == cid
            n_cls = int(mask.sum())
            if n_cls == 0:
                per_class[id_to_name[cid]] = None
                continue
            cls_vals = min_side_scaled[mask]
            cls_thresh = {}
            for t in MIN_SIDE_THRESHOLDS:
                n = int(np.sum(cls_vals < t))
                cls_thresh[f"under_{t}px"] = {"count": n, "pct": pct(n, n_cls)}
            per_class[id_to_name[cid]] = {
                "n": n_cls,
                "median_min_side_px": float(np.median(cls_vals)),
                "thresholds": cls_thresh,
            }
            if S == FLAG_SIZE:
                loss_pct = cls_thresh[f"under_{FLAG_MIN_SIDE}px"]["pct"]
                if loss_pct > FLAG_LOSS_PCT:
                    flagged_classes.append({
                        "class": id_to_name[cid],
                        "pct_under_16px_at_672": loss_pct,
                        "n": n_cls,
                    })

        letterbox[S] = {
            "overall": {"min_side_px": overall_stats, "thresholds": thresh_counts},
            "per_class": per_class,
        }
        log(f"Letterbox S={S}: overall min-side {overall_stats}, thresholds {thresh_counts}")

    flagged_classes.sort(key=lambda x: -x["pct_under_16px_at_672"])
    log(f"Classes losing >{FLAG_LOSS_PCT}% of instances below {FLAG_MIN_SIDE}px min-side at S={FLAG_SIZE}: "
        f"{[c['class'] for c in flagged_classes]}")

    return {
        "overall_r": overall_r,
        "per_class_r": per_class_r,
        "letterbox": letterbox,
        "flagged_classes_672": flagged_classes,
    }, r


# ---------------------------------------------------------------------------
# Step 2: full-dataset scan (EXIF + phash), then derived analysis
# ---------------------------------------------------------------------------

def _clean_exif_str(s):
    """EXIF ASCII fields are fixed-width and NUL-padded; Pillow doesn't strip the
    padding, so raw values like 'OPPO Reno6 Z 5G\\x00\\x00...' leak NUL bytes into
    any text built from them. Strip padding/whitespace; empty-after-strip -> None."""
    if not isinstance(s, str):
        return s
    s = s.split("\x00", 1)[0].strip()
    return s or None


def _dms_to_decimal(dms, ref):
    try:
        d, m, s = float(dms[0]), float(dms[1]), float(dms[2])
    except Exception:
        return None
    dec = d + m / 60.0 + s / 3600.0
    if ref in ("S", "W"):
        dec = -dec
    return dec


def _scan_one(path):
    out = {
        "datetime": None, "gps": None, "model": None,
        "lens_model": None, "lens_make": None, "maker_note_len": None,
        "readable": True, "phash_bits": None,
    }
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if exif:
                out["model"] = _clean_exif_str(exif.get(272))
                dt = exif.get(306)
                try:
                    exif_ifd = exif.get_ifd(0x8769)
                except Exception:
                    exif_ifd = {}
                if not dt and exif_ifd:
                    dt = exif_ifd.get(36867) or exif_ifd.get(36868)
                out["datetime"] = _clean_exif_str(dt)
                if exif_ifd:
                    out["lens_model"] = _clean_exif_str(exif_ifd.get(42036))
                    out["lens_make"] = _clean_exif_str(exif_ifd.get(42035))
                    mn = exif_ifd.get(37500)
                    if mn is not None:
                        try:
                            out["maker_note_len"] = len(mn)
                        except Exception:
                            out["maker_note_len"] = -1
                try:
                    gps_ifd = exif.get_ifd(0x8825)
                    if gps_ifd:
                        lat, lat_ref = gps_ifd.get(2), gps_ifd.get(1)
                        lon, lon_ref = gps_ifd.get(4), gps_ifd.get(3)
                        if lat and lon and lat_ref and lon_ref:
                            dlat = _dms_to_decimal(lat, lat_ref)
                            dlon = _dms_to_decimal(lon, lon_ref)
                            if dlat is not None and dlon is not None:
                                out["gps"] = (dlat, dlon)
                except Exception:
                    pass

            import imagehash
            img.draft("L", (32, 32))
            h = imagehash.phash(img)
            out["phash_bits"] = h.hash.flatten().astype(np.uint8)
    except Exception:
        out["readable"] = False
    return out


def run_full_scan(data, limit=None):
    images = data["images"] if limit is None else data["images"][:limit]
    cache_key = len(images)
    if os.path.exists(SCRATCH_CACHE):
        try:
            with open(SCRATCH_CACHE, "rb") as f:
                cached = pickle.load(f)
            if cached.get("n") == cache_key and cached.get("filenames") == [im["filename"] for im in images]:
                log(f"Using cached scan of {cache_key} images from {SCRATCH_CACHE}")
                return cached["results"]
        except Exception:
            pass

    log(f"Scanning {len(images)} images (EXIF + phash, single pass)...")
    results = []
    t0 = time.time()
    for i, img in enumerate(images):
        path = os.path.join(IMAGES_DIR, img["filename"])
        results.append(_scan_one(path))
        if (i + 1) % 1000 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(images) - (i + 1)) / rate
            log(f"  scanned {i+1}/{len(images)}  ({rate:.1f} img/s, ETA {eta/60:.1f} min)")
    log(f"Scan complete in {(time.time()-t0)/60:.1f} min")

    unreadable = sum(1 for r in results if not r["readable"])
    log(f"Unreadable/failed: {unreadable}/{len(images)}")

    try:
        os.makedirs(os.path.dirname(SCRATCH_CACHE), exist_ok=True)
        with open(SCRATCH_CACHE, "wb") as f:
            pickle.dump({"n": cache_key, "filenames": [im["filename"] for im in images], "results": results}, f)
        log(f"Cached scan results to {SCRATCH_CACHE}")
    except Exception as e:
        log(f"WARNING: could not write scan cache: {e}")

    return results


def compute_phash_clusters(data, scan_results, thresholds):
    """Computes the pairwise Hamming distance matrix once and derives connected
    components at every threshold in `thresholds`, reused by steps 2 and 3."""
    n = len(scan_results)
    valid_idx = [i for i, r in enumerate(scan_results) if r["phash_bits"] is not None]
    log(f"Valid phash for {len(valid_idx)}/{n} images")
    bits = np.stack([scan_results[i]["phash_bits"] for i in valid_idx]).astype(np.float32)

    log("Computing full pairwise Hamming distance matrix via matmul...")
    t0 = time.time()
    ones_minus = 1.0 - bits
    D = bits @ ones_minus.T + ones_minus @ bits.T
    D = np.round(D).astype(np.uint8)
    np.fill_diagonal(D, 255)
    log(f"Distance matrix ({D.shape}) computed in {time.time()-t0:.1f}s")

    by_threshold = {}
    for thresh in thresholds:
        mask = D <= thresh
        rows, cols = np.nonzero(mask)
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(valid_idx), len(valid_idx)))
        n_components, labels = connected_components(graph, directed=False)
        sizes = Counter(labels.tolist())
        by_threshold[thresh] = {"labels": labels, "sizes": sizes}

    return {"valid_idx": valid_idx, "by_threshold": by_threshold}


def step2_duplicates_bursts(data, scan_results, phash_clusters):
    log("=== Step 2: full-dataset duplicate/burst detection ===")
    images = data["images"]
    filenames = [im["filename"] for im in images]
    n = len(images)
    valid_idx = phash_clusters["valid_idx"]

    phash_clusters_by_threshold = {}
    for thresh in PHASH_THRESHOLDS:
        labels = phash_clusters["by_threshold"][thresh]["labels"]
        sizes = phash_clusters["by_threshold"][thresh]["sizes"]
        cluster_sizes = [c for c in sizes.values() if c > 1]
        total_in_clusters = sum(cluster_sizes)

        cluster_members = defaultdict(list)
        for local_i, lbl in enumerate(labels):
            if sizes[lbl] > 1:
                cluster_members[lbl].append(filenames[valid_idx[local_i]])
        top10 = sorted(cluster_members.items(), key=lambda kv: -len(kv[1]))[:10]

        size_hist = Counter(cluster_sizes)
        phash_clusters_by_threshold[thresh] = {
            "non_singleton_clusters": len(cluster_sizes),
            "total_images_in_clusters": total_in_clusters,
            "pct_of_images": pct(total_in_clusters, n),
            "cluster_size_histogram": {str(k): v for k, v in sorted(size_hist.items())},
            "top_10_largest_clusters": [
                {"size": len(members), "filenames": members} for _, members in top10
            ],
        }
        log(f"phash threshold {thresh}: {len(cluster_sizes)} non-singleton clusters, "
            f"{total_in_clusters} images ({pct(total_in_clusters, n):.2f}%)")

    labels_at_overlap_threshold = phash_clusters["by_threshold"][OVERLAP_PHASH_THRESHOLD]["labels"]
    sizes_at_overlap = phash_clusters["by_threshold"][OVERLAP_PHASH_THRESHOLD]["sizes"]

    # EXIF coverage
    n_dt = sum(1 for r in scan_results if r["datetime"])
    n_gps = sum(1 for r in scan_results if r["gps"])
    n_model = sum(1 for r in scan_results if r["model"])
    n_lens = sum(1 for r in scan_results if r["lens_model"] or r["lens_make"])
    n_makernote = sum(1 for r in scan_results if r["maker_note_len"] is not None)
    log(f"EXIF coverage over {n} images: datetime={n_dt} ({pct(n_dt,n):.1f}%), "
        f"gps={n_gps} ({pct(n_gps,n):.1f}%), model={n_model} ({pct(n_model,n):.1f}%), "
        f"lens={n_lens} ({pct(n_lens,n):.1f}%), maker_note={n_makernote} ({pct(n_makernote,n):.1f}%)")

    exif_coverage = {
        "datetime": {"count": n_dt, "pct": pct(n_dt, n)},
        "gps": {"count": n_gps, "pct": pct(n_gps, n)},
        "camera_model": {"count": n_model, "pct": pct(n_model, n)},
        "lens": {"count": n_lens, "pct": pct(n_lens, n)},
        "maker_note": {"count": n_makernote, "pct": pct(n_makernote, n)},
    }

    # timestamp bursts
    from datetime import datetime as dt_cls
    def parse_dt(s):
        try:
            return dt_cls.strptime(s, "%Y:%m:%d %H:%M:%S")
        except Exception:
            return None

    dt_items = []
    for i, r in enumerate(scan_results):
        if r["datetime"]:
            parsed = parse_dt(r["datetime"])
            if parsed:
                dt_items.append((parsed, i))
    dt_items.sort()

    bursts_by_gap = {}
    image_in_burst = {}
    for gap in BURST_GAPS:
        groups = []
        if dt_items:
            current = [dt_items[0]]
            for item in dt_items[1:]:
                if (item[0] - current[-1][0]).total_seconds() <= gap:
                    current.append(item)
                else:
                    groups.append(current)
                    current = [item]
            groups.append(current)
        multi = [g for g in groups if len(g) > 1]
        total_in = sum(len(g) for g in multi)
        size_hist = Counter(len(g) for g in multi)
        bursts_by_gap[gap] = {
            "n_groups_multi_image": len(multi),
            "total_images_in_groups": total_in,
            "pct_of_timestamped": pct(total_in, len(dt_items)),
            "size_histogram": {str(k): v for k, v in sorted(size_hist.items())},
        }
        log(f"Timestamp bursts at <{gap}s: {len(multi)} groups, {total_in} images "
            f"({pct(total_in, len(dt_items)):.1f}% of {len(dt_items)} timestamped)")
        if gap == 60:
            in_burst_set = set()
            for g in multi:
                for _, idx in g:
                    in_burst_set.add(idx)
            image_in_burst = in_burst_set

    # GPS clustering (guard against IFDRational zero-denominator -> NaN, which raises no
    # exception during parsing but breaks cKDTree; also drop out-of-range lat/lon)
    def _valid_latlon(lat, lon):
        return (math.isfinite(lat) and math.isfinite(lon)
                and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0)

    n_gps_dropped_invalid = sum(
        1 for r in scan_results if r["gps"] and not _valid_latlon(r["gps"][0], r["gps"][1])
    )
    if n_gps_dropped_invalid:
        log(f"WARNING: dropping {n_gps_dropped_invalid} images with non-finite/out-of-range GPS EXIF")
    gps_items = [(i, r["gps"][0], r["gps"][1]) for i, r in enumerate(scan_results)
                 if r["gps"] and _valid_latlon(r["gps"][0], r["gps"][1])]
    gps_cluster_info = {"n_with_gps": len(gps_items), "n_dropped_invalid": n_gps_dropped_invalid,
                        "n_clusters": 0, "cluster_size_histogram": {}}
    if len(gps_items) >= 2:
        lats = np.array([g[1] for g in gps_items])
        lons = np.array([g[2] for g in gps_items])
        mean_lat_rad = math.radians(float(np.mean(lats)))
        x = lons * 111320.0 * math.cos(mean_lat_rad)
        y = lats * 111320.0
        pts = np.column_stack([x, y])
        tree = cKDTree(pts)
        pairs = tree.query_pairs(r=GPS_CLUSTER_METERS)
        rows = [p[0] for p in pairs] + [p[1] for p in pairs]
        cols = [p[1] for p in pairs] + [p[0] for p in pairs]
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(gps_items), len(gps_items)))
        n_comp, labels = connected_components(graph, directed=False)
        sizes = Counter(labels.tolist())
        cluster_sizes = [c for c in sizes.values() if c > 1]
        gps_cluster_info = {
            "n_with_gps": len(gps_items),
            "n_dropped_invalid": n_gps_dropped_invalid,
            "n_clusters_multi_image": len(cluster_sizes),
            "total_images_in_clusters": sum(cluster_sizes),
            "cluster_size_histogram": {str(k): v for k, v in Counter(cluster_sizes).items()},
        }
    log(f"GPS proximity clusters (<{GPS_CLUSTER_METERS}m): {gps_cluster_info}")

    # overlap: phash cluster membership vs exif burst membership at 60s
    phash_nonsingleton_valid = set()
    for local_i, lbl in enumerate(labels_at_overlap_threshold):
        if sizes_at_overlap[lbl] > 1:
            phash_nonsingleton_valid.add(valid_idx[local_i])

    both_defined = [i for i in range(n) if scan_results[i]["phash_bits"] is not None and scan_results[i]["datetime"]]
    in_phash_cluster = [i for i in both_defined if i in phash_nonsingleton_valid]
    in_exif_burst = [i for i in both_defined if i in image_in_burst]
    in_both = [i for i in both_defined if i in phash_nonsingleton_valid and i in image_in_burst]

    overlap = {
        "images_with_both_signals": len(both_defined),
        "in_phash_nonsingleton_cluster": len(in_phash_cluster),
        "in_exif_burst_60s": len(in_exif_burst),
        "in_both": len(in_both),
        "pct_of_phash_clustered_also_in_burst": pct(len(in_both), len(in_phash_cluster)),
        "pct_of_burst_also_phash_clustered": pct(len(in_both), len(in_exif_burst)),
        "note": f"Restricted to the {len(both_defined)} images with both a valid phash and a "
                f"parseable EXIF timestamp; phash clustering uses threshold={OVERLAP_PHASH_THRESHOLD}, "
                f"EXIF burst uses the 60s gap grouping.",
    }
    log(f"Overlap: {overlap}")

    return {
        "n_images_scanned": n,
        "n_unreadable": sum(1 for r in scan_results if not r["readable"]),
        "phash_clusters_by_threshold": phash_clusters_by_threshold,
        "exif_coverage": exif_coverage,
        "timestamp_bursts": bursts_by_gap,
        "gps_clusters": gps_cluster_info,
        "phash_exif_overlap": overlap,
    }


# ---------------------------------------------------------------------------
# Step 3: resolution buckets
# ---------------------------------------------------------------------------

def step3_resolution_buckets(data, scan_results, per_class_counts_global, id_to_name, phash_clusters):
    log("=== Step 3: resolution as a batch signal ===")
    images = data["images"]
    res_of_id = {img["id"]: (img["width"], img["height"]) for img in images}
    res_counts = Counter(res_of_id.values())
    resolutions = sorted(res_counts.keys())
    log(f"{len(resolutions)} distinct resolutions")

    # bucket via connected components on |dw|<=2 and |dh|<=2
    n_res = len(resolutions)
    edges_r, edges_c = [], []
    for i in range(n_res):
        wi, hi = resolutions[i]
        for j in range(i + 1, n_res):
            wj, hj = resolutions[j]
            if abs(wi - wj) <= 2 and abs(hi - hj) <= 2:
                edges_r += [i, j]
                edges_c += [j, i]
    graph = csr_matrix((np.ones(len(edges_r), dtype=np.int8), (edges_r, edges_c)), shape=(n_res, n_res))
    n_comp, labels = connected_components(graph, directed=False)
    log(f"Resolutions collapse into {n_comp} buckets under +/-2px tolerance")

    bucket_of_res = {resolutions[i]: int(labels[i]) for i in range(n_res)}
    image_id_to_bucket = {img["id"]: bucket_of_res[res_of_id[img["id"]]] for img in images}
    bucket_image_ids = defaultdict(list)
    for img in images:
        bucket_image_ids[image_id_to_bucket[img["id"]]].append(img["id"])

    anns_by_image = defaultdict(list)
    for a in data["annotations"]:
        anns_by_image[a["image_id"]].append(a)

    global_total_instances = sum(r["instances"] for r in per_class_counts_global)
    global_frac_by_cid = {r["category_id"]: r["instances"] / global_total_instances for r in per_class_counts_global}

    idx_by_filename = {r["filename"]: i for i, r in enumerate(data["images"])}
    model_by_id = {}
    for img, scan in zip(data["images"], scan_results):
        model_by_id[img["id"]] = scan["model"]

    # phash cluster purity at OVERLAP_PHASH_THRESHOLD, reusing the shared clustering pass
    valid_idx = phash_clusters["valid_idx"]
    phash_labels = phash_clusters["by_threshold"][OVERLAP_PHASH_THRESHOLD]["labels"]
    phash_label_sizes = phash_clusters["by_threshold"][OVERLAP_PHASH_THRESHOLD]["sizes"]
    image_id_of_valid_idx = [data["images"][i]["id"] for i in valid_idx]

    cluster_to_buckets = defaultdict(set)
    for local_i, lbl in enumerate(phash_labels):
        if phash_label_sizes[lbl] > 1:
            iid = image_id_of_valid_idx[local_i]
            cluster_to_buckets[lbl].add(image_id_to_bucket[iid])
    non_singleton_clusters = [lbl for lbl, sz in phash_label_sizes.items() if sz > 1]
    pure_clusters = sum(1 for lbl in non_singleton_clusters if len(cluster_to_buckets[lbl]) == 1)

    buckets_out = []
    for b, img_ids in sorted(bucket_image_ids.items(), key=lambda kv: -len(kv[1])):
        res_list = sorted({res_of_id[iid] for iid in img_ids})
        entry = {
            "bucket_id": b,
            "resolutions": [f"{w}x{h}" for w, h in res_list],
            "image_count": len(img_ids),
        }
        models = Counter(model_by_id[iid] for iid in img_ids if model_by_id.get(iid))
        entry["distinct_camera_models"] = len(models)
        entry["most_common_camera_model"] = models.most_common(1)[0] if models else None

        if len(img_ids) > 200:
            cls_count = Counter()
            for iid in img_ids:
                for a in anns_by_image.get(iid, ()):
                    cls_count[a["category_id"]] += 1
            total = sum(cls_count.values())
            per_class_pct = {}
            max_dev = 0.0
            chi2 = 0.0
            for r in per_class_counts_global:
                cid = r["category_id"]
                obs = cls_count.get(cid, 0)
                obs_pct = pct(obs, total)
                global_pct = global_frac_by_cid[cid] * 100
                dev = abs(obs_pct - global_pct)
                max_dev = max(max_dev, dev)
                exp = global_frac_by_cid[cid] * total
                if exp > 0:
                    chi2 += (obs - exp) ** 2 / exp
                per_class_pct[r["name"]] = {"obs_pct": obs_pct, "global_pct": global_pct, "deviation_pp": dev}
            entry["total_instances"] = total
            entry["max_deviation_pp"] = max_dev
            entry["chi_square"] = chi2
            entry["per_class_pct"] = per_class_pct
        buckets_out.append(entry)

    return {
        "n_distinct_resolutions": len(resolutions),
        "resolution_table": [{"width": w, "height": h, "count": res_counts[(w, h)]} for w, h in resolutions],
        "n_buckets": int(n_comp),
        "buckets": buckets_out,
        "phash_cluster_purity": {
            "threshold_used": OVERLAP_PHASH_THRESHOLD,
            "non_singleton_clusters": len(non_singleton_clusters),
            "clusters_pure_single_bucket": pure_clusters,
            "pct_pure": pct(pure_clusters, len(non_singleton_clusters)) if non_singleton_clusters else None,
        },
    }


def compute_global_per_class_counts(data, categories):
    inst_count = Counter(a["category_id"] for a in data["annotations"])
    id_to_name = {c["id"]: c["name"] for c in categories}
    return [{"category_id": cid, "name": id_to_name[cid], "instances": inst_count.get(cid, 0)}
            for cid in sorted(id_to_name)]


# ---------------------------------------------------------------------------
# Step 4: visual annotation audit
# ---------------------------------------------------------------------------

def _class_color(cid):
    h = (cid % 34) / 34.0
    rr, gg, bb = colorsys.hsv_to_rgb(h, 0.65, 0.95)
    return (int(rr * 255), int(gg * 255), int(bb * 255))


def _luminance(rgb):
    r, g, b = [c / 255 for c in rgb]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _render_annotated(image_rec, anns, id_to_name, out_path, font_label):
    path = os.path.join(IMAGES_DIR, image_rec["filename"])
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, 1200.0 / max(w, h))
        if scale < 1.0:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        draw = ImageDraw.Draw(im)
        for a in anns:
            x, y, bw, bh = a["bbox"]
            x0, y0, x1, y1 = x * scale, y * scale, (x + bw) * scale, (y + bh) * scale
            color = _class_color(a["category_id"])
            draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
            label = id_to_name[a["category_id"]]
            tb = draw.textbbox((0, 0), label, font=font_label)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty0 = max(0, y0 - th - 6)
            draw.rectangle([x0, ty0, x0 + tw + 6, ty0 + th + 6], fill=color)
            textcolor = (255, 255, 255) if _luminance(color) < 0.55 else (0, 0, 0)
            draw.text((x0 + 3, ty0 + 2), label, fill=textcolor, font=font_label)
        im.save(out_path, quality=90)


def _make_contact_sheet(image_paths, captions, out_path, cols, tile_w, tile_h, font, caption_h=22, bg=(24, 24, 24)):
    n = len(image_paths)
    rows = math.ceil(n / cols)
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + caption_h)), bg)
    draw = ImageDraw.Draw(sheet)
    for i, (p, cap) in enumerate(zip(image_paths, captions)):
        r, c = divmod(i, cols)
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((tile_w, tile_h), Image.LANCZOS)
            x0 = c * tile_w + (tile_w - im.width) // 2
            y0 = r * (tile_h + caption_h) + (tile_h - im.height) // 2
            sheet.paste(im, (x0, y0))
        cy = r * (tile_h + caption_h) + tile_h
        draw.text((c * tile_w + 4, cy + 2), cap, fill=(255, 255, 255), font=font)
    sheet.save(out_path, quality=88)


def step4_visual_audit(data, id_to_name, r_array):
    log("=== Step 4: visual annotation audit ===")
    os.makedirs(AUDIT_DIR, exist_ok=True)

    anns_by_image = defaultdict(list)
    for a in data["annotations"]:
        anns_by_image[a["image_id"]].append(a)
    images_by_id = {img["id"]: img for img in data["images"]}
    counts = {iid: len(anns) for iid, anns in anns_by_image.items()}

    pool_1 = [iid for iid, c in counts.items() if c == 1]
    pool_2_5 = [iid for iid, c in counts.items() if 2 <= c <= 5]
    sorted_by_count = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    sel_top = [iid for iid, c in sorted_by_count[:10]]

    def has_bias(iid):
        return any(id_to_name[a["category_id"]] in BIAS_CLASSES for a in anns_by_image[iid])

    rng = random.Random(RNG_SEED)

    def biased_sample(pool, k):
        biased = [iid for iid in pool if has_bias(iid)]
        rest = [iid for iid in pool if not has_bias(iid)]
        rng.shuffle(biased)
        rng.shuffle(rest)
        chosen = biased[:k]
        if len(chosen) < k:
            chosen += rest[: k - len(chosen)]
        return chosen

    sel_1 = biased_sample(pool_1, 15)
    sel_2_5 = biased_sample(pool_2_5, 15)
    log(f"Selected {len(sel_1)} single-annotation, {len(sel_2_5)} 2-5 annotation, {len(sel_top)} top-annotation images "
        f"(bias classes: {sorted(BIAS_CLASSES)})")

    font_label = ImageFont.truetype(FONT_PATH, 16)
    font_caption = ImageFont.truetype(FONT_PATH, 13)

    def render_group(image_ids):
        out = []
        for iid in image_ids:
            img_rec = images_by_id[iid]
            anns = anns_by_image[iid]
            out_name = f"{iid}_{len(anns)}ann.jpg"
            out_path = os.path.join(AUDIT_DIR, out_name)
            _render_annotated(img_rec, anns, id_to_name, out_path, font_label)
            out.append({"image_id": iid, "path": out_path, "filename": out_name,
                        "n_ann": counts[iid], "has_bias_class": has_bias(iid)})
        return out

    rendered = {
        "single_annotation": render_group(sel_1),
        "2_to_5_annotations": render_group(sel_2_5),
        "most_annotations": render_group(sel_top),
    }
    log(f"Rendered {sum(len(v) for v in rendered.values())} annotated JPEGs to {AUDIT_DIR}")

    def sheet(entries, out_name, cols, tile):
        paths = [e["path"] for e in entries]
        captions = [f"{e['image_id']} ({e['n_ann']})" for e in entries]
        _make_contact_sheet(paths, captions, os.path.join(AUDIT_DIR, out_name), cols, tile, tile, font_caption)

    all_entries = rendered["single_annotation"] + rendered["2_to_5_annotations"] + rendered["most_annotations"]
    sheet(all_entries, "contact_sheet_overview.jpg", cols=8, tile=180)
    sheet(rendered["single_annotation"], "contact_sheet_single_annotation.jpg", cols=5, tile=300)
    sheet(rendered["2_to_5_annotations"], "contact_sheet_2_to_5_annotations.jpg", cols=5, tile=300)
    sheet(rendered["most_annotations"], "contact_sheet_most_annotations.jpg", cols=5, tile=300)
    log("Wrote 4 contact sheets to docs/audit/")

    single_ann_ids = set(pool_1)
    r_values = [r_array[idx] for idx, a in enumerate(data["annotations"]) if a["image_id"] in single_ann_ids]
    r_stats = percentiles(r_values)
    log(f"r distribution for all {len(pool_1)} single-annotation images: n={len(r_values)} {r_stats}")

    return {
        "pool_sizes": {"exactly_1": len(pool_1), "2_to_5": len(pool_2_5), "total_images": len(data["images"])},
        "selected": {k: [{kk: vv for kk, vv in e.items() if kk != "path"} for e in v] for k, v in rendered.items()},
        "single_annotation_r_distribution": {"n": len(r_values), **r_stats},
        "contact_sheets": [
            "contact_sheet_overview.jpg", "contact_sheet_single_annotation.jpg",
            "contact_sheet_2_to_5_annotations.jpg", "contact_sheet_most_annotations.jpg",
        ],
    }


# ---------------------------------------------------------------------------
# Step 5: detection cap headroom
# ---------------------------------------------------------------------------

def step5_detection_cap(data, id_to_name):
    log("=== Step 5: detection cap headroom ===")
    anns_by_image = defaultdict(list)
    for a in data["annotations"]:
        anns_by_image[a["image_id"]].append(a)

    counts = np.array([len(anns_by_image.get(img["id"], ())) for img in data["images"]])
    hist = Counter(counts.tolist())
    over = {t: int(np.sum(counts > t)) for t in CAP_THRESHOLDS}
    log(f"Instances/image: min={counts.min()} median={float(np.median(counts))} max={counts.max()}")
    log(f"Counts over thresholds: {over}")

    over33 = []
    for img in data["images"]:
        anns = anns_by_image.get(img["id"], ())
        if len(anns) > 33:
            cls_count = Counter(id_to_name[a["category_id"]] for a in anns)
            over33.append({
                "image_id": img["id"], "filename": img["filename"],
                "resolution": f"{img['width']}x{img['height']}",
                "n_annotations": len(anns),
                "class_composition": dict(cls_count),
            })
    over33.sort(key=lambda x: -x["n_annotations"])
    log(f"{len(over33)} images with >33 instances")

    return {
        "histogram": {str(k): v for k, v in sorted(hist.items())},
        "min": int(counts.min()), "median": float(np.median(counts)), "max": int(counts.max()),
        "over_thresholds": {str(t): v for t, v in over.items()},
        "images_over_33": over33,
    }


# ---------------------------------------------------------------------------
# Render outputs
# ---------------------------------------------------------------------------

def _fmt_pct_stats(d, precision=1):
    return ", ".join(f"{k}={v:.{precision}f}" for k, v in d.items() if v is not None)


def render_markdown(results):
    lines = []
    lines.append("# Marine debris training dataset — profile part 2\n")
    lines.append("Appends four follow-ups to `dataset-profile.md`. Read-only against "
                  "`data/raw/`; numbers and images only, no split recommendations here.\n")

    if "relative_box_size" in results:
        r1 = results["relative_box_size"]
        lines.append("## 1. Relative box size + letterbox simulation\n")
        lines.append(f"Overall r = sqrt(box area)/sqrt(image area): {_fmt_pct_stats(r1['overall_r'], precision=4)}\n")
        lines.append("### Per-class r (p5/p25/median/p75/p95)\n")
        lines.append("| class | p5 | p25 | median | p75 | p95 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, stats in r1["per_class_r"].items():
            if not stats:
                continue
            lines.append(f"| {name} | {stats['p5']:.4f} | {stats['p25']:.4f} | {stats['p50']:.4f} | "
                          f"{stats['p75']:.4f} | {stats['p95']:.4f} |")
        lines.append("")

        for S, lb in r1["letterbox"].items():
            ov = lb["overall"]
            lines.append(f"### Letterbox to {S}x{S}\n")
            lines.append(f"Min-side px — {_fmt_pct_stats(ov['min_side_px'])}")
            th = ov["thresholds"]
            lines.append(f"Under 8px: {th['under_8px']['count']} ({th['under_8px']['pct']:.2f}%); "
                          f"under 16px: {th['under_16px']['count']} ({th['under_16px']['pct']:.2f}%); "
                          f"under 32px: {th['under_32px']['count']} ({th['under_32px']['pct']:.2f}%)\n")
            lines.append("| class | n | median min-side px | %<8px | %<16px | %<32px |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for name, pc in lb["per_class"].items():
                if not pc:
                    continue
                t = pc["thresholds"]
                lines.append(f"| {name} | {pc['n']} | {pc['median_min_side_px']:.1f} | "
                              f"{t['under_8px']['pct']:.2f}% | {t['under_16px']['pct']:.2f}% | "
                              f"{t['under_32px']['pct']:.2f}% |")
            lines.append("")

        lines.append(f"**Classes losing >{FLAG_LOSS_PCT}% of instances below {FLAG_MIN_SIDE}px min-side "
                      f"at S={FLAG_SIZE}:**\n")
        if r1["flagged_classes_672"]:
            for c in r1["flagged_classes_672"]:
                lines.append(f"- {c['class']}: {c['pct_under_16px_at_672']:.2f}% of {c['n']} instances")
        else:
            lines.append("- none")
        lines.append("")

    if "duplicates_and_bursts" in results:
        d2 = results["duplicates_and_bursts"]
        lines.append("## 2. Full-dataset duplicate and burst detection\n")
        lines.append(f"Scanned {d2['n_images_scanned']} images, {d2['n_unreadable']} unreadable.\n")
        lines.append("### Perceptual-hash connected components\n")
        lines.append("| Hamming threshold | non-singleton clusters | images in clusters | % of dataset |")
        lines.append("|---:|---:|---:|---:|")
        for t, c in d2["phash_clusters_by_threshold"].items():
            lines.append(f"| {t} | {c['non_singleton_clusters']} | {c['total_images_in_clusters']} | "
                          f"{c['pct_of_images']:.2f}% |")
        lines.append("")
        for t, c in d2["phash_clusters_by_threshold"].items():
            lines.append(f"**Top 10 largest clusters at threshold {t}:**")
            for cl in c["top_10_largest_clusters"]:
                lines.append(f"- size {cl['size']}: {cl['filenames']}")
            lines.append("")

        ec = d2["exif_coverage"]
        lines.append("### EXIF coverage (all images)\n")
        for k, v in ec.items():
            lines.append(f"- {k}: {v['count']} ({v['pct']:.1f}%)")
        lines.append("")

        lines.append("### Timestamp bursts\n")
        for gap, b in d2["timestamp_bursts"].items():
            lines.append(f"- <{gap}s gap: {b['n_groups_multi_image']} groups, "
                          f"{b['total_images_in_groups']} images ({b['pct_of_timestamped']:.1f}% of timestamped)")
        lines.append("")

        gps = d2["gps_clusters"]
        lines.append(f"### GPS proximity clusters (<{GPS_CLUSTER_METERS}m)\n")
        lines.append(f"- images with valid GPS: {gps.get('n_with_gps', 0)} "
                      f"({gps.get('n_dropped_invalid', 0)} dropped for non-finite/out-of-range EXIF GPS rationals), "
                      f"multi-image clusters: {gps.get('n_clusters_multi_image', 0)}, "
                      f"total images in clusters: {gps.get('total_images_in_clusters', 0)}\n")

        ov = d2["phash_exif_overlap"]
        lines.append("### phash cluster vs EXIF burst overlap\n")
        lines.append(f"- {ov['note']}")
        lines.append(f"- images with both signals: {ov['images_with_both_signals']}")
        lines.append(f"- in phash cluster: {ov['in_phash_nonsingleton_cluster']}, "
                      f"in EXIF burst: {ov['in_exif_burst_60s']}, in both: {ov['in_both']}")
        lines.append(f"- % of phash-clustered also in a burst: {ov['pct_of_phash_clustered_also_in_burst']:.1f}%")
        lines.append(f"- % of burst images also phash-clustered: {ov['pct_of_burst_also_phash_clustered']:.1f}%\n")

    if "resolution_buckets" in results:
        r3 = results["resolution_buckets"]
        lines.append("## 3. Resolution as a batch signal\n")
        lines.append(f"{r3['n_distinct_resolutions']} distinct resolutions collapse into "
                      f"{r3['n_buckets']} buckets under +/-2px tolerance.\n")
        lines.append("### Full resolution table\n")
        lines.append("| width | height | count |")
        lines.append("|---:|---:|---:|")
        for row in r3["resolution_table"]:
            lines.append(f"| {row['width']} | {row['height']} | {row['count']} |")
        lines.append("")

        lines.append("### Buckets\n")
        lines.append("| bucket | resolutions | images | distinct cameras | top camera | max dev (pp) | chi2 |")
        lines.append("|---:|---|---:|---:|---|---:|---:|")
        for b in r3["buckets"]:
            top_cam = b["most_common_camera_model"][0] if b.get("most_common_camera_model") else "-"
            maxdev = f"{b['max_deviation_pp']:.2f}" if "max_deviation_pp" in b else "-"
            chi2 = f"{b['chi_square']:.1f}" if "chi_square" in b else "-"
            lines.append(f"| {b['bucket_id']} | {', '.join(b['resolutions'])} | {b['image_count']} | "
                          f"{b['distinct_camera_models']} | {top_cam} | {maxdev} | {chi2} |")
        lines.append("")

        pp = r3["phash_cluster_purity"]
        lines.append(f"### Bucket vs phash-cluster purity (threshold={pp['threshold_used']})\n")
        lines.append(f"- non-singleton phash clusters: {pp['non_singleton_clusters']}")
        lines.append(f"- clusters entirely within one resolution bucket: {pp['clusters_pure_single_bucket']} "
                      f"({pp['pct_pure']:.1f}%)" if pp['pct_pure'] is not None else "- n/a (no non-singleton clusters)")
        lines.append("")

    if "visual_audit" in results:
        r4 = results["visual_audit"]
        lines.append("## 4. Visual annotation audit\n")
        ps = r4["pool_sizes"]
        lines.append(f"Pools: {ps['exactly_1']} images with exactly 1 annotation, {ps['2_to_5']} with 2-5, "
                      f"out of {ps['total_images']} total images.\n")
        lines.append("Contact sheets: " + ", ".join(f"`docs/audit/{s}`" for s in r4["contact_sheets"]) + "\n")
        for group, entries in r4["selected"].items():
            lines.append(f"### {group} ({len(entries)} images)\n")
            for e in entries:
                bias = " (bias class)" if e["has_bias_class"] else ""
                plural = "annotation" if e["n_ann"] == 1 else "annotations"
                lines.append(f"- `docs/audit/{e['filename']}` — {e['n_ann']} {plural}{bias}")
            lines.append("")
        rd = r4["single_annotation_r_distribution"]
        lines.append(f"### r distribution for all {rd['n']} single-annotation images\n")
        lines.append(f"{_fmt_pct_stats({k: v for k, v in rd.items() if k != 'n'}, precision=4)}\n")

    if "detection_cap" in results:
        r5 = results["detection_cap"]
        lines.append("## 5. Detection cap headroom\n")
        lines.append(f"Instances/image: min={r5['min']} median={r5['median']} max={r5['max']}\n")
        lines.append("| threshold | images over |")
        lines.append("|---|---:|")
        for t, v in r5["over_thresholds"].items():
            lines.append(f"| >{t} | {v} |")
        lines.append("")
        lines.append(f"### Images with >33 instances ({len(r5['images_over_33'])})\n")
        for img in r5["images_over_33"]:
            comp = ", ".join(f"{k}:{v}" for k, v in sorted(img["class_composition"].items(), key=lambda kv: -kv[1]))
            lines.append(f"- `{img['filename']}` ({img['resolution']}, {img['n_annotations']} instances): {comp}")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", default="1,2,3,4,5", help="comma-separated step numbers to run")
    parser.add_argument("--scan-limit", type=int, default=None, help="smoke-test step 2's scan on a subset")
    args = parser.parse_args()
    steps = {int(s) for s in args.steps.split(",")}

    os.makedirs(DOCS_DIR, exist_ok=True)
    data, images_by_id, categories, id_to_name, anns_by_image = load_data()
    log(f"Loaded {len(data['images'])} images, {len(data['annotations'])} annotations, {len(categories)} categories")

    results = {}
    r_array = None

    if 1 in steps or 4 in steps:
        step1_result, r_array = step1_relative_size(data, id_to_name, images_by_id)
        if 1 in steps:
            results["relative_box_size"] = step1_result

    scan_results = None
    scan_data = data
    if args.scan_limit is not None:
        scan_data = dict(data)
        scan_data["images"] = data["images"][: args.scan_limit]

    phash_clusters = None
    if 2 in steps or 3 in steps:
        scan_results = run_full_scan(data, limit=args.scan_limit)

    if 2 in steps:
        phash_clusters = compute_phash_clusters(scan_data, scan_results, PHASH_THRESHOLDS)
        results["duplicates_and_bursts"] = step2_duplicates_bursts(scan_data, scan_results, phash_clusters)

    if 3 in steps:
        if phash_clusters is None:
            phash_clusters = compute_phash_clusters(scan_data, scan_results, [OVERLAP_PHASH_THRESHOLD])
        global_counts = compute_global_per_class_counts(data, categories)
        results["resolution_buckets"] = step3_resolution_buckets(
            scan_data, scan_results, global_counts, id_to_name, phash_clusters)

    if 4 in steps:
        results["visual_audit"] = step4_visual_audit(data, id_to_name, r_array)

    if 5 in steps:
        results["detection_cap"] = step5_detection_cap(data, id_to_name)

    log("=== Writing outputs ===")
    md = render_markdown(results)
    md_path = os.path.join(DOCS_DIR, "dataset-profile-2.md")
    with open(md_path, "w") as f:
        f.write(md)
    log(f"Wrote {md_path}")

    json_path = os.path.join(DOCS_DIR, "dataset-profile-2.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
