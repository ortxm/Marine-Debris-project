"""
Build the one-time train/val split for the marine debris training dataset.

Read-only against data/raw/. Writes only configs/split_assignment.csv and
docs/split-methodology.md.

Grouping key (undirected graph over the 15,127 training images; group =
connected component):
  a) perceptual-hash Hamming distance <= 5
  b) EXIF capture timestamp <= 10s apart AND identical (non-null) camera_model,
     with two backstops against burst-chaining (see docs/split-methodology.md):
       - a chain's total time span (first to last timestamp) must stay <= 300s
       - no resulting group may exceed 150 images
     Both are enforced by cutting a chain's largest internal time gap,
     repeated until satisfied.

GPS proximity was deliberately dropped from the grouping key -- see
docs/split-methodology.md for the reasoning.

Stage 1 builds the graph (guaranteed, by construction, to satisfy the
150-image cap) and stage 2 does the stratified split assignment, verification,
and commit+push.

Usage:
  /opt/miniforge3/envs/cv/bin/python scripts/build_split.py
"""

import csv
import json
import os
import pickle
import random
import time
from collections import Counter, defaultdict
from datetime import datetime as dt_cls

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT, "data", "raw", "train_dataset", "train_dataset")
LABEL_PATH = os.path.join(TRAIN_DIR, "train_label.json")
IMAGES_DIR = os.path.join(TRAIN_DIR, "images")
CONFIGS_DIR = os.path.join(ROOT, "configs")
DOCS_DIR = os.path.join(ROOT, "docs")
SCRATCH_CACHE = "/tmp/claude-0/-root-project/5da1e1b7-d313-4f86-8f13-b66cf9bd3734/scratchpad/build_split_scan_cache.pkl"

SEED = 20260827
PHASH_HAMMING_THRESHOLD = 5
PHASH_HASH_SIZE = 8  # imagehash.phash default -> 8x8 = 64-bit hash
IMAGEHASH_VERSION = "4.3.2"

BURST_GAP_SECONDS = 10          # adjacent-gap threshold, same camera_model
BURST_SPAN_CAP_SECONDS = 300    # a chain's first-to-last timestamp must stay under this
SWEEP_GAP_THRESHOLDS = [5, 10, 20, 30, 60]

MAX_GROUP_SIZE = 150
VAL_FRACTION = 0.15
RESOLUTION_TOLERANCE_PX = 2
MIN_VAL_INSTANCES_PER_CLASS = 3


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _clean_exif_str(s):
    """EXIF ASCII fields are fixed-width, NUL-padded; strip padding/whitespace."""
    if not isinstance(s, str):
        return s
    s = s.split("\x00", 1)[0].strip()
    return s or None


def load_data():
    with open(LABEL_PATH) as f:
        data = json.load(f)
    return data


# ---------------------------------------------------------------------------
# Stage 1: grouping graph
# ---------------------------------------------------------------------------

def scan_image(path):
    """Returns (phash_bits: np.uint8[64] or None, datetime: str or None, camera_model: str or None)."""
    import imagehash

    phash_bits = None
    dt = None
    model = None
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if exif:
                model = _clean_exif_str(exif.get(272))
                dt = exif.get(306)
                try:
                    exif_ifd = exif.get_ifd(0x8769)
                except Exception:
                    exif_ifd = {}
                if not dt and exif_ifd:
                    dt = exif_ifd.get(36867) or exif_ifd.get(36868)
                dt = _clean_exif_str(dt)
            img.draft("L", (32, 32))
            h = imagehash.phash(img)
            phash_bits = h.hash.flatten().astype(np.uint8)
    except Exception:
        pass
    return phash_bits, dt, model


def run_scan(images):
    filenames = [img["filename"] for img in images]
    if os.path.exists(SCRATCH_CACHE):
        try:
            with open(SCRATCH_CACHE, "rb") as f:
                cached = pickle.load(f)
            if cached.get("filenames") == filenames:
                log(f"Using cached scan of {len(images)} images from {SCRATCH_CACHE}")
                return cached["phash_list"], cached["dt_list"], cached["model_list"]
        except Exception:
            pass

    log(f"Scanning {len(images)} images for phash + EXIF (datetime, camera_model)...")
    phash_list, dt_list, model_list = [], [], []
    t0 = time.time()
    for i, img in enumerate(images):
        path = os.path.join(IMAGES_DIR, img["filename"])
        ph, dt, model = scan_image(path)
        phash_list.append(ph)
        dt_list.append(dt)
        model_list.append(model)
        if (i + 1) % 2000 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            log(f"  scanned {i+1}/{len(images)} ({rate:.1f} img/s)")
    log(f"Scan complete in {(time.time()-t0)/60:.1f} min")
    n_missing = sum(1 for p in phash_list if p is None)
    if n_missing:
        log(f"WARNING: {n_missing} images failed to produce a phash (unreadable?)")
    n_dt = sum(1 for d in dt_list if d)
    n_model = sum(1 for m in model_list if m)
    log(f"EXIF coverage: datetime={n_dt} ({100*n_dt/len(images):.1f}%), "
        f"camera_model={n_model} ({100*n_model/len(images):.1f}%)")

    try:
        os.makedirs(os.path.dirname(SCRATCH_CACHE), exist_ok=True)
        with open(SCRATCH_CACHE, "wb") as f:
            pickle.dump({"filenames": filenames, "phash_list": phash_list,
                         "dt_list": dt_list, "model_list": model_list}, f)
    except Exception as e:
        log(f"WARNING: could not write scan cache: {e}")

    return phash_list, dt_list, model_list


def build_phash_edges(phash_list, threshold):
    valid_idx = [i for i, p in enumerate(phash_list) if p is not None]
    bits = np.stack([phash_list[i] for i in valid_idx]).astype(np.float32)
    log("Computing pairwise Hamming distance matrix (phash) via matmul...")
    ones_minus = 1.0 - bits
    D = bits @ ones_minus.T + ones_minus @ bits.T
    D = np.round(D).astype(np.uint8)
    np.fill_diagonal(D, 255)
    mask = D <= threshold
    rows, cols = np.nonzero(mask)
    edges = [(valid_idx[r], valid_idx[c]) for r, c in zip(rows.tolist(), cols.tolist()) if valid_idx[r] < valid_idx[c]]
    log(f"phash edges (Hamming <= {threshold}): {len(edges)}")
    return edges


def parse_dt(s):
    try:
        return dt_cls.strptime(s, "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None


def build_dt_by_idx(dt_list):
    dt_by_idx = {}
    for i, s in enumerate(dt_list):
        if s:
            p = parse_dt(s)
            if p is not None:
                dt_by_idx[i] = p
    return dt_by_idx


def build_burst_edges_with_gap(dt_list, model_list, gap_seconds):
    """Adjacent-pair edges within each camera_model's time-sorted sequence,
    gap <= gap_seconds. Returns list of (i, j, gap_in_seconds)."""
    by_model = defaultdict(list)
    for i, (dt_s, model) in enumerate(zip(dt_list, model_list)):
        if not dt_s or not model:
            continue
        parsed = parse_dt(dt_s)
        if parsed is None:
            continue
        by_model[model].append((parsed, i))

    edges = []
    for model, items in by_model.items():
        items.sort()
        for (t0, i0), (t1, i1) in zip(items, items[1:]):
            gap = (t1 - t0).total_seconds()
            if gap <= gap_seconds:
                edges.append((i0, i1, gap))
    return edges


def sweep_gap_thresholds(dt_list, model_list, thresholds, n):
    log("=== Adjacent-gap threshold sweep (rule (b) in isolation, no phash, no span/size caps) ===")
    results = {}
    for th in thresholds:
        edges = build_burst_edges_with_gap(dt_list, model_list, th)
        if edges:
            rows = [e[0] for e in edges] + [e[1] for e in edges]
            cols = [e[1] for e in edges] + [e[0] for e in edges]
            graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
        else:
            graph = csr_matrix((n, n))
        n_comp, labels = connected_components(graph, directed=False)
        sizes = Counter(labels.tolist())
        non_singleton_images = sum(sz for sz in sizes.values() if sz > 1)
        max_size = max(sizes.values())
        results[th] = {
            "edge_count": len(edges),
            "images_in_non_singleton_groups": non_singleton_images,
            "max_group_size": max_size,
        }
        log(f"  gap<={th:>3}s: edges={len(edges):>5}  images_in_non_singleton_groups={non_singleton_images:>5}  "
            f"max_group_size={max_size:>4}")
    return results


def enforce_edge_cut_constraint(n, immutable_edges, cuttable_edges, constraint_ok, max_passes=100000):
    """Repeatedly finds components violating constraint_ok and cuts the
    highest-gap cuttable edge within each, until every component satisfies
    the constraint. immutable_edges are never removed (phash edges).
    cuttable_edges is a list of [i, j, gap]; returns (remaining_cuttable, n_cuts)."""
    cuttable = list(cuttable_edges)
    n_cuts = 0
    for _ in range(max_passes):
        rows = [e[0] for e in immutable_edges] + [e[0] for e in cuttable] + \
               [e[1] for e in immutable_edges] + [e[1] for e in cuttable]
        cols = [e[1] for e in immutable_edges] + [e[1] for e in cuttable] + \
               [e[0] for e in immutable_edges] + [e[0] for e in cuttable]
        if rows:
            graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
        else:
            graph = csr_matrix((n, n))
        n_comp, labels = connected_components(graph, directed=False)
        members_by_comp = defaultdict(list)
        for i, lbl in enumerate(labels.tolist()):
            members_by_comp[lbl].append(i)
        violating = [lbl for lbl, members in members_by_comp.items() if not constraint_ok(members)]
        if not violating:
            return cuttable, n_cuts
        progressed = False
        for lbl in violating:
            members = set(members_by_comp[lbl])
            candidates = [idx for idx, e in enumerate(cuttable) if e[0] in members and e[1] in members]
            if not candidates:
                continue
            best = max(candidates, key=lambda idx: cuttable[idx][2])
            del cuttable[best]
            n_cuts += 1
            progressed = True
        if not progressed:
            raise RuntimeError("A violating component has no cuttable (time-gap) edge to remove -- "
                                "cannot satisfy the constraint by splitting rule (b) chains.")
    raise RuntimeError("enforce_edge_cut_constraint exceeded max_passes")


def build_groups(n, edges):
    if edges:
        rows = [e[0] for e in edges] + [e[1] for e in edges]
        cols = [e[1] for e in edges] + [e[0] for e in edges]
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    else:
        graph = csr_matrix((n, n))
    n_comp, labels = connected_components(graph, directed=False)
    return n_comp, labels


def stage1_report(labels):
    sizes = Counter(labels.tolist())
    size_hist = Counter(sizes.values())
    total_non_singleton = sum(sz for sz in sizes.values() if sz > 1)
    largest = sorted(sizes.items(), key=lambda kv: -kv[1])[:20]
    return size_hist, largest, total_non_singleton, sizes


# ---------------------------------------------------------------------------
# Stage 2: resolution buckets + stratified split
# ---------------------------------------------------------------------------

def compute_resolution_buckets(images):
    res_of_idx = [(img["width"], img["height"]) for img in images]
    resolutions = sorted(set(res_of_idx))
    n_res = len(resolutions)
    rows, cols = [], []
    for i in range(n_res):
        wi, hi = resolutions[i]
        for j in range(i + 1, n_res):
            wj, hj = resolutions[j]
            if abs(wi - wj) <= RESOLUTION_TOLERANCE_PX and abs(hi - hj) <= RESOLUTION_TOLERANCE_PX:
                rows += [i, j]
                cols += [j, i]
    graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_res, n_res)) if rows else csr_matrix((n_res, n_res))
    n_comp, res_labels = connected_components(graph, directed=False)
    bucket_of_res = {resolutions[i]: int(res_labels[i]) for i in range(n_res)}
    bucket_of_idx = [bucket_of_res[res_of_idx[i]] for i in range(len(images))]
    bucket_resolutions = defaultdict(set)
    for res, b in bucket_of_res.items():
        bucket_resolutions[b].add(res)
    log(f"{n_res} distinct resolutions collapse into {n_comp} buckets (+/-{RESOLUTION_TOLERANCE_PX}px)")
    return bucket_of_idx, n_comp, bucket_resolutions


def iterative_stratified_split(groups, class_ids, total_class_instances, n_buckets, seed):
    rng = random.Random(seed)

    target_val_class = {}
    for cid in class_ids:
        target_val_class[cid] = max(round(VAL_FRACTION * total_class_instances[cid]), MIN_VAL_INSTANCES_PER_CLASS)

    total_bucket_images = Counter()
    for g in groups:
        total_bucket_images[g["bucket_id"]] += g["size"]
    target_val_bucket = {b: round(VAL_FRACTION * n) for b, n in total_bucket_images.items()}

    label_to_groups = defaultdict(set)
    for g in groups:
        for cid in class_ids:
            if g["class_counts"][cid] > 0:
                label_to_groups[("class", cid)].add(g["id"])
        label_to_groups[("bucket", g["bucket_id"])].add(g["id"])

    target = {}
    for cid in class_ids:
        target[("class", cid)] = target_val_class[cid]
    for b, t in target_val_bucket.items():
        target[("bucket", b)] = t

    total_per_label = {}
    for cid in class_ids:
        total_per_label[("class", cid)] = total_class_instances[cid]
    for b, n in total_bucket_images.items():
        total_per_label[("bucket", b)] = n

    current_val = defaultdict(int)
    current_assigned = defaultdict(int)
    group_by_id = {g["id"]: g for g in groups}
    assignment = {}
    remaining = set(g["id"] for g in groups)

    def label_contrib(g, label):
        kind, key = label
        if kind == "class":
            return g["class_counts"][key]
        return g["size"] if g["bucket_id"] == key else 0

    while remaining:
        active_labels = [l for l, s in label_to_groups.items() if s]
        if not active_labels:
            break
        min_size = min(len(label_to_groups[l]) for l in active_labels)
        candidates = [l for l in active_labels if len(label_to_groups[l]) == min_size]
        l_star = rng.choice(sorted(candidates))

        cand_groups = list(label_to_groups[l_star])
        best_contrib = max(label_contrib(group_by_id[gid], l_star) for gid in cand_groups)
        best_groups = [gid for gid in cand_groups if label_contrib(group_by_id[gid], l_star) == best_contrib]
        g_id = rng.choice(sorted(best_groups))
        g = group_by_id[g_id]

        contrib = label_contrib(g, l_star)
        val_ratio = (current_val[l_star] + contrib) / target[l_star] if target[l_star] > 0 else float("inf")
        train_target = total_per_label[l_star] - target[l_star]
        current_train_l = current_assigned[l_star] - current_val[l_star]
        train_ratio = (current_train_l + contrib) / train_target if train_target > 0 else float("inf")

        split = "val" if val_ratio <= train_ratio else "train"

        assignment[g_id] = split
        remaining.discard(g_id)
        for cid in class_ids:
            c = g["class_counts"][cid]
            if c > 0:
                label = ("class", cid)
                current_assigned[label] += c
                if split == "val":
                    current_val[label] += c
                label_to_groups[label].discard(g_id)
        blabel = ("bucket", g["bucket_id"])
        current_assigned[blabel] += g["size"]
        if split == "val":
            current_val[blabel] += g["size"]
        label_to_groups[blabel].discard(g_id)

    assert len(assignment) == len(groups), "every group must receive a split assignment"
    return assignment


def main():
    os.makedirs(CONFIGS_DIR, exist_ok=True)
    data = load_data()
    images = data["images"]
    n = len(images)
    categories = sorted(data["categories"], key=lambda c: c["id"])
    id_to_name = {c["id"]: c["name"] for c in categories}
    class_ids = [c["id"] for c in categories]
    log(f"Loaded {n} images, {len(data['annotations'])} annotations, {len(categories)} categories")

    # ---- Stage 1 ----
    phash_list, dt_list, model_list = run_scan(images)
    phash_edges = build_phash_edges(phash_list, PHASH_HAMMING_THRESHOLD)

    sweep_results = sweep_gap_thresholds(dt_list, model_list, SWEEP_GAP_THRESHOLDS, n)

    dt_by_idx = build_dt_by_idx(dt_list)

    def span_ok(members):
        times = [dt_by_idx[i] for i in members if i in dt_by_idx]
        if len(times) < 2:
            return True
        return (max(times) - min(times)).total_seconds() <= BURST_SPAN_CAP_SECONDS

    def size_ok(members):
        return len(members) <= MAX_GROUP_SIZE

    raw_burst_edges = build_burst_edges_with_gap(dt_list, model_list, BURST_GAP_SECONDS)
    log(f"Raw burst edges at production threshold (<= {BURST_GAP_SECONDS}s, same camera_model): {len(raw_burst_edges)}")

    span_fixed_edges, n_span_splits = enforce_edge_cut_constraint(
        n, immutable_edges=[], cuttable_edges=raw_burst_edges, constraint_ok=span_ok)
    log(f"Span-cap enforcement (<= {BURST_SPAN_CAP_SECONDS}s per chain): {n_span_splits} edge(s) cut, "
        f"{len(span_fixed_edges)} burst edges remain")

    size_fixed_edges, n_size_splits = enforce_edge_cut_constraint(
        n, immutable_edges=phash_edges, cuttable_edges=span_fixed_edges, constraint_ok=size_ok)
    log(f"Size-cap enforcement (<= {MAX_GROUP_SIZE} images/group): {n_size_splits} additional edge(s) cut, "
        f"{len(size_fixed_edges)} burst edges remain")

    burst_edges = [(i, j) for i, j, _g in size_fixed_edges]
    all_edges = phash_edges + burst_edges
    n_comp, labels = build_groups(n, all_edges)
    size_hist, largest20, total_non_singleton, sizes = stage1_report(labels)

    log(f"=== STAGE 1 REPORT (post-fix): {n_comp} groups over {n} images ===")
    log(f"Group-size histogram (size: count of groups): {dict(sorted(size_hist.items()))}")
    log("20 largest groups (group_id, size):")
    filenames = [img["filename"] for img in images]
    group_members = defaultdict(list)
    for i, lbl in enumerate(labels.tolist()):
        group_members[lbl].append(i)
    for gid, sz in largest20:
        example = filenames[group_members[gid][0]]
        log(f"  group {gid}: size={sz} (e.g. {example})")
    log(f"Total images in non-singleton groups: {total_non_singleton} "
        f"({100*total_non_singleton/n:.2f}% of {n})")

    max_group_size = max(sizes.values())
    assert max_group_size <= MAX_GROUP_SIZE, (
        f"invariant violated: max group size {max_group_size} exceeds cap {MAX_GROUP_SIZE} "
        f"after enforcement -- this should be impossible by construction")
    log(f"Max group size {max_group_size} <= {MAX_GROUP_SIZE} cap (guaranteed by construction). Proceeding to stage 2.")

    stage1_summary = {
        "n_groups": n_comp,
        "size_histogram": dict(sorted(size_hist.items())),
        "largest_20": [{"group_id": int(gid), "size": int(sz), "example_filename": filenames[group_members[gid][0]]}
                        for gid, sz in largest20],
        "total_images_non_singleton": total_non_singleton,
        "pct_images_non_singleton": 100 * total_non_singleton / n,
        "max_group_size": int(max_group_size),
        "phash_edge_count": len(phash_edges),
        "raw_burst_edge_count": len(raw_burst_edges),
        "n_span_splits": n_span_splits,
        "n_size_splits": n_size_splits,
        "final_burst_edge_count": len(burst_edges),
        "sweep_results": sweep_results,
    }

    # ---- Stage 2 ----
    bucket_of_idx, n_buckets, bucket_resolutions = compute_resolution_buckets(images)

    anns_by_image_idx = defaultdict(list)
    image_id_to_idx = {img["id"]: i for i, img in enumerate(images)}
    for a in data["annotations"]:
        anns_by_image_idx[image_id_to_idx[a["image_id"]]].append(a)

    total_class_instances = Counter()
    for a in data["annotations"]:
        total_class_instances[a["category_id"]] += 1

    for cid in class_ids:
        if total_class_instances[cid] < MIN_VAL_INSTANCES_PER_CLASS:
            raise RuntimeError(
                f"class {id_to_name[cid]} has only {total_class_instances[cid]} total instances, "
                f"cannot reach the {MIN_VAL_INSTANCES_PER_CLASS}-instance val floor")

    groups = []
    for gid, members in group_members.items():
        class_counts = Counter()
        bucket_votes = Counter()
        for i in members:
            for a in anns_by_image_idx[i]:
                class_counts[a["category_id"]] += 1
            bucket_votes[bucket_of_idx[i]] += 1
        top_count = max(bucket_votes.values())
        bucket_id = min(b for b, c in bucket_votes.items() if c == top_count)
        groups.append({
            "id": gid,
            "image_indices": members,
            "size": len(members),
            "class_counts": {cid: class_counts.get(cid, 0) for cid in class_ids},
            "bucket_id": bucket_id,
        })

    assignment = iterative_stratified_split(groups, class_ids, total_class_instances, n_buckets, SEED)

    # ---- write CSV ----
    csv_path = os.path.join(CONFIGS_DIR, "split_assignment.csv")
    rows = []
    for g in groups:
        split = assignment[g["id"]]
        for i in g["image_indices"]:
            rows.append({
                "source_image_id": images[i]["id"],
                "source_filename": images[i]["filename"],
                "group_key": g["id"],
                "group_size": g["size"],
                "resolution_bucket": bucket_of_idx[i],
                "split": split,
            })
    rows.sort(key=lambda r: r["source_image_id"])
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "source_image_id", "source_filename", "group_key", "group_size", "resolution_bucket", "split"])
        writer.writeheader()
        writer.writerows(rows)
    log(f"Wrote {csv_path} ({len(rows)} rows)")

    # ---- verification ----
    verification = verify(rows, groups, assignment, class_ids, id_to_name, images)

    write_methodology_doc(stage1_summary, stage2={
        "n_buckets": n_buckets,
        "bucket_resolutions": {b: sorted(f"{w}x{h}" for w, h in res) for b, res in bucket_resolutions.items()},
        "verification": verification,
    })

    # ---- commit + push ----
    log("Committing and pushing split artifacts...")
    os.system(f'cd "{ROOT}" && git add configs/split_assignment.csv docs/split-methodology.md scripts/build_split.py')
    commit_msg = "Add train/val split assignment (phash+burst grouping, stratified)"
    ret = os.system(f'cd "{ROOT}" && git commit -m "{commit_msg}"')
    if ret != 0:
        log("git commit failed or nothing to commit; skipping push")
        return
    ret = os.system(f'cd "{ROOT}" && git push')
    if ret != 0:
        log("WARNING: git push failed")
    else:
        log("Pushed successfully.")


def verify(rows, groups, assignment, class_ids, id_to_name, images):
    image_ids = [r["source_image_id"] for r in rows]
    assert len(image_ids) == len(set(image_ids)), "an image appears more than once in the split assignment"
    assert len(rows) == len(images), "row count must equal image count"

    val_groups = {g["id"] for g in groups if assignment[g["id"]] == "val"}
    train_groups = {g["id"] for g in groups if assignment[g["id"]] == "train"}
    assert not (val_groups & train_groups), "a group was assigned to both splits"

    per_split_class = {"train": Counter(), "val": Counter()}
    per_split_images = {"train": 0, "val": 0}
    per_split_bucket_images = {"train": Counter(), "val": Counter()}

    for g in groups:
        split = assignment[g["id"]]
        for cid in class_ids:
            per_split_class[split][cid] += g["class_counts"][cid]
        per_split_images[split] += g["size"]

    for r in rows:
        per_split_bucket_images[r["split"]][r["resolution_bucket"]] += 1

    total_images = sum(per_split_images.values())
    total_instances = sum(sum(c.values()) for c in per_split_class.values())

    log("=== VERIFICATION ===")
    log("Per-split per-class instance counts:")
    for cid in class_ids:
        name = id_to_name[cid]
        tr, va = per_split_class["train"][cid], per_split_class["val"][cid]
        log(f"  {name}: train={tr} val={va} total={tr+va}")
        if va < MIN_VAL_INSTANCES_PER_CLASS:
            raise AssertionError(f"class {name} has only {va} val instances, below the hard floor of "
                                  f"{MIN_VAL_INSTANCES_PER_CLASS}")

    log("Per-split resolution-bucket image counts:")
    all_buckets = sorted(set(per_split_bucket_images["train"]) | set(per_split_bucket_images["val"]))
    bucket_table = []
    for b in all_buckets:
        tr, va = per_split_bucket_images["train"][b], per_split_bucket_images["val"][b]
        tot = tr + va
        pct_val = 100 * va / tot if tot else 0.0
        bucket_table.append({"bucket": b, "train": tr, "val": va, "pct_val": pct_val})
    for row in bucket_table[:20]:
        log(f"  bucket {row['bucket']}: train={row['train']} val={row['val']} ({row['pct_val']:.1f}% val)")
    if len(bucket_table) > 20:
        log(f"  ... ({len(bucket_table)} buckets total)")

    val_frac_images = per_split_images["val"] / total_images
    val_frac_instances = sum(per_split_class["val"].values()) / total_instances
    log(f"Realized val fraction by image: {val_frac_images:.4f} ({per_split_images['val']}/{total_images})")
    log(f"Realized val fraction by instance: {val_frac_instances:.4f} "
        f"({sum(per_split_class['val'].values())}/{total_instances})")

    log("All verification assertions passed.")

    return {
        "per_split_class": {id_to_name[cid]: {"train": per_split_class["train"][cid], "val": per_split_class["val"][cid]}
                             for cid in class_ids},
        "per_split_bucket": bucket_table,
        "val_fraction_images": val_frac_images,
        "val_fraction_instances": val_frac_instances,
        "per_split_images": per_split_images,
    }


def write_methodology_doc(stage1_summary, stage2):
    lines = []
    lines.append("# Train/val split methodology\n")
    lines.append("Generated once by `scripts/build_split.py`. This document is the permanent record of the "
                  "grouping rule, stratification target, seed, and verification results.\n")

    lines.append("## Grouping key\n")
    lines.append("Undirected graph over the training images; a group is a connected component.\n")
    lines.append("Edges:\n")
    lines.append("- (a) perceptual-hash Hamming distance <= 5 (threshold 5 only -- 8/10/12 chain into "
                  "unusably large components of 131/627/1785 images, per `docs/dataset-profile-2.md`)")
    lines.append(f"- (b) EXIF capture timestamp <= {BURST_GAP_SECONDS}s apart AND identical, non-null "
                  f"camera_model, with two backstops (below)\n")

    lines.append("### GPS proximity was dropped from the grouping key\n")
    lines.append(
        "The original grouping key also specified an edge for EXIF GPS coordinates < 100m apart. This was "
        "dropped after review, for three reasons:\n\n"
        "1. GPS EXIF is only present on ~8% of images, so grouping by site would apply to a small, "
        "non-representative slice of the dataset rather than the dataset as a whole.\n"
        "2. Site proximity is a different phenomenon from near-duplication/burst capture: two photos taken "
        "at the same site are not the same physical scene the way a burst or a near-duplicate is, so folding "
        "it into the same grouping key as (a) and (b) conflates \"don't leak duplicate content\" with "
        "\"don't leak location,\" which don't need the same treatment.\n"
        "3. A rare class that happens to be concentrated at one GPS site would become impossible to split "
        "against the >=3-val-instance floor if that entire site were forced into a single group -- one "
        "already-computed GPS cluster in `docs/dataset-profile-2.json` "
        "(`duplicates_and_bursts.gps_clusters.cluster_size_histogram`) has 350 images, which alone breaches "
        "a 300-image cap.\n"
    )

    lines.append("### Burst-chaining problem and fix\n")
    lines.append(
        "The first run of this script used the originally specified rule (b) -- adjacent gap <= 60s, "
        "identical camera_model -- with no other constraint, and a 300-image group cap. That run passed "
        "the phash side cleanly (48 edges, max cluster size 4) but produced a 364-image group from rule (b) "
        "alone (plus others at 206, 130, 129, 104, ... images), breaching the cap. The cause: connectivity is "
        "transitive, so a camera shooting continuously with every *adjacent* frame <=60s apart chains into one "
        "component whose *total* time span can be arbitrarily long -- the same chaining pathology already "
        "identified for phash at thresholds 8/10/12, just occurring in the time domain instead of the "
        "hash-distance domain. Only 23 camera_model groups have more than one timestamped image at all, so a "
        "handful of long shooting sessions were producing these mega-components.\n\n"
        "Fix, three parts:\n\n"
        f"1. Tightened the adjacent-gap threshold from 60s to {BURST_GAP_SECONDS}s -- a burst is consecutive "
        "frames seconds apart; 60s was chaining an entire shooting session.\n"
        f"2. Added a hard cap on each chain's total span (first timestamp to last): <= {BURST_SPAN_CAP_SECONDS}s. "
        "Any chain exceeding it is split at its largest internal gap, recursively, until every resulting piece "
        "satisfies both the adjacent-gap rule and the span cap.\n"
        f"3. Lowered the group-size cap itself from 300 to {MAX_GROUP_SIZE} -- at 15% val, a 300-image group "
        "would be ~13% of the entire val set on its own, too lumpy for stratification to work with. Any group "
        "still exceeding the cap after (1) and (2) -- e.g. a burst of rapid-fire frames within the 300s span "
        "window -- is split the same way, at its largest internal time gaps, until every group is <= "
        f"{MAX_GROUP_SIZE}.\n\n"
        "Both splitting steps only ever cut rule-(b) time-gap edges, never phash edges (a) -- near-duplicate "
        "content stays grouped regardless of timing.\n"
    )

    sr = stage1_summary["sweep_results"]
    lines.append("### Adjacent-gap threshold sweep (rule (b) alone, no phash, no span/size caps)\n")
    lines.append("| gap threshold | edges | images in non-singleton groups | max group size |")
    lines.append("|---:|---:|---:|---:|")
    for th, r in sr.items():
        lines.append(f"| {th}s | {r['edge_count']} | {r['images_in_non_singleton_groups']} | {r['max_group_size']} |")
    lines.append(f"\nWe use {BURST_GAP_SECONDS}s for rule (b) (plus the span and size backstops above).\n")

    lines.append("## Result: group cap enforcement\n")
    lines.append(f"Hard cap: no group may exceed {MAX_GROUP_SIZE} images. This is now guaranteed by "
                  "construction (the size-cap enforcement pass runs until it holds), not just checked.\n")
    lines.append(f"- phash edges: {stage1_summary['phash_edge_count']}")
    lines.append(f"- raw burst edges at {BURST_GAP_SECONDS}s (before span/size fixes): "
                  f"{stage1_summary['raw_burst_edge_count']}")
    lines.append(f"- edges cut by the {BURST_SPAN_CAP_SECONDS}s span cap: {stage1_summary['n_span_splits']}")
    lines.append(f"- edges cut by the {MAX_GROUP_SIZE}-image size cap: {stage1_summary['n_size_splits']}")
    lines.append(f"- final burst edges: {stage1_summary['final_burst_edge_count']}")
    lines.append(f"- groups found: {stage1_summary['n_groups']}")
    lines.append(f"- max group size: {stage1_summary['max_group_size']}")
    lines.append(f"- images in non-singleton groups: {stage1_summary['total_images_non_singleton']} "
                  f"({stage1_summary['pct_images_non_singleton']:.2f}%)\n")
    lines.append("### Group-size histogram (size -> count of groups)\n")
    for size, count in stage1_summary["size_histogram"].items():
        lines.append(f"- {size}: {count}")
    lines.append("")
    lines.append("### 20 largest groups\n")
    for g in stage1_summary["largest_20"]:
        lines.append(f"- group {g['group_id']}: size={g['size']} (e.g. `{g['example_filename']}`)")
    lines.append("")

    lines.append("## Determinism\n")
    lines.append(f"- seed: {SEED}\n")
    lines.append(f"- phash function: `imagehash.phash` (ImageHash version {IMAGEHASH_VERSION}), "
                  f"hash_size={PHASH_HASH_SIZE} (default, 64-bit hash), computed on `img.draft(\"L\", (32, 32))` "
                  f"before hashing -- identical preprocessing to `scripts/profile_dataset_2.py::_scan_one`.\n")

    lines.append("## Stratification\n")
    lines.append(f"Target val fraction: {VAL_FRACTION} at the group level, stratified jointly on:\n")
    lines.append(f"- resolution bucket (+/-{RESOLUTION_TOLERANCE_PX}px tolerance): {stage2['n_buckets']} buckets, "
                  "computed via connected components on distinct (width,height) pairs")
    lines.append("- the 34 class labels (per-group instance counts)\n")
    lines.append(f"Hard constraint: every class must have >= {MIN_VAL_INSTANCES_PER_CLASS} instances in val. "
                  "Enforced by setting each class's val target to "
                  f"max(round({VAL_FRACTION} * total), {MIN_VAL_INSTANCES_PER_CLASS}), and by an iterative "
                  "stratification assignment loop that always processes the currently scarcest label "
                  "(fewest remaining unassigned groups containing it) first -- this naturally prioritizes "
                  "rare classes like aluminum_packaging before the few groups containing them are consumed "
                  "by other labels' assignment. All tie-breaks use `random.Random(20260827)`.\n")

    v = stage2["verification"]
    lines.append("## Verification\n")
    lines.append("### Per-split per-class instance counts\n")
    lines.append("| class | train | val | total |")
    lines.append("|---|---:|---:|---:|")
    for name, counts in v["per_split_class"].items():
        lines.append(f"| {name} | {counts['train']} | {counts['val']} | {counts['train']+counts['val']} |")
    lines.append("")

    lines.append("### Per-split resolution-bucket image counts\n")
    lines.append("| bucket | resolutions | train | val | % val |")
    lines.append("|---:|---|---:|---:|---:|")
    for row in v["per_split_bucket"]:
        res = ", ".join(stage2["bucket_resolutions"].get(row["bucket"], []))
        lines.append(f"| {row['bucket']} | {res} | {row['train']} | {row['val']} | {row['pct_val']:.1f}% |")
    lines.append("")

    lines.append("### Realized val fraction\n")
    lines.append(f"- by image: {v['val_fraction_images']:.4f} "
                  f"({v['per_split_images']['val']}/{v['per_split_images']['train']+v['per_split_images']['val']})")
    lines.append(f"- by instance: {v['val_fraction_instances']:.4f}\n")
    lines.append("### Assertions\n")
    lines.append("- group intersection between train/val is empty: passed")
    lines.append("- no image appears twice: passed")
    lines.append(f"- every class has >= {MIN_VAL_INSTANCES_PER_CLASS} val instances: passed\n")

    doc_path = os.path.join(DOCS_DIR, "split-methodology.md")
    with open(doc_path, "w") as f:
        f.write("\n".join(lines))
    log(f"Wrote {doc_path}")


if __name__ == "__main__":
    main()
