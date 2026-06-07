from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foodrec.dataset import load_instances, load_labels, load_split, resolve_tray_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the UNIMIB2016 paper split and GT annotations.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--image-dir", default="original")
    args = parser.parse_args()

    labels = load_labels(args.data_dir)
    train = load_split(args.data_dir, "TrainingSet.mat")
    test = load_split(args.data_dir, "TestSet.mat")
    instances = load_instances(args.data_dir)
    by_split = Counter(item.split for item in instances)
    by_label = Counter(item.label for item in instances)
    missing = sorted(
        {
            item.tray_id
            for item in instances
            if resolve_tray_image(args.data_dir, item.tray_id, image_dir=args.image_dir) is None
        }
    )
    report = {
        "labels": len(labels),
        "train_trays": len(train),
        "test_trays": len(test),
        "instances": len(instances),
        "instances_by_split": dict(by_split),
        "labels_with_instances": len(by_label),
        "missing_images": len(missing),
        "first_missing_images": missing[:10],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

