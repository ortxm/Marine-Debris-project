"""
STEP 5b -- test-set INVENTORY ONLY. Runs NO predictions on the test set.
Counts images, reports resolution distribution, confirms clean decode for
every image, and checks the filename convention against train.
data/raw/test_dataset/ is read-only per CLAUDE.md and is touched here only
via PIL.Image.open (read) -- nothing is written back.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEST_DIR = ROOT / "data/raw/test_dataset/prelim test set"
TRAIN_LABEL_JSON = ROOT / "data/raw/train_dataset/train_dataset/train_label.json"

TRAIN_FNAME_RE = re.compile(r"^[0-9a-f]{16}\.jpg$")


def main():
    test_files = sorted(p for p in TEST_DIR.iterdir() if p.is_file())
    print(f"=== STEP 5b: test set inventory ({TEST_DIR}) ===")
    print(f"file count: {len(test_files)}")

    with open(TRAIN_LABEL_JSON) as f:
        td = json.load(f)
    train_fnames = [im["filename"] for im in td["images"]]
    n_train_match = sum(1 for f in train_fnames if TRAIN_FNAME_RE.match(f))
    print(f"\ntrain filename convention check: {n_train_match}/{len(train_fnames)} train "
          f"filenames match ^[0-9a-f]{{16}}\\.jpg$ (16 lowercase hex chars + .jpg)")

    n_test_match = sum(1 for p in test_files if TRAIN_FNAME_RE.match(p.name))
    print(f"test filename convention check: {n_test_match}/{len(test_files)} test filenames "
          f"match the same pattern")
    non_matching = [p.name for p in test_files if not TRAIN_FNAME_RE.match(p.name)]
    if non_matching:
        print(f"non-matching test filenames (first 10): {non_matching[:10]}")

    resolutions = Counter()
    decode_failures = []
    for p in test_files:
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                w, h = im.size
                mode = im.mode
                fmt = im.format
            resolutions[(w, h)] += 1
        except Exception as e:
            decode_failures.append((p.name, str(e)))

    print(f"\ndecode check: {len(test_files) - len(decode_failures)}/{len(test_files)} decoded cleanly")
    if decode_failures:
        print(f"DECODE FAILURES ({len(decode_failures)}):")
        for fname, err in decode_failures[:20]:
            print(f"  {fname}: {err}")

    print(f"\nresolution distribution: {len(resolutions)} distinct (w,h) pairs")
    for (w, h), count in resolutions.most_common(30):
        print(f"  {w}x{h}: {count}")
    if len(resolutions) > 30:
        print(f"  ... ({len(resolutions) - 30} more distinct resolutions not shown)")

    # cross-check: any test filename collides with a train filename (would
    # indicate overlap/leakage) -- reported only, not acted on
    train_fname_set = set(train_fnames)
    overlap = [p.name for p in test_files if p.name in train_fname_set]
    print(f"\ntest filenames also present in train_label.json: {len(overlap)}"
          f"{' -- ' + str(overlap[:10]) if overlap else ''}")

    return dict(count=len(test_files), resolutions=dict(resolutions),
                decode_failures=decode_failures, overlap_with_train=overlap)


if __name__ == "__main__":
    main()
