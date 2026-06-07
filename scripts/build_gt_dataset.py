from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foodrec.paper import PATCH_SIZE
from foodrec.prepare import build_gt_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the GT-only ROI and patch dataset used by the paper branch.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/gt_paper"))
    parser.add_argument("--image-dir", default="original")
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    parser.add_argument("--no-food-per-instance", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    report = build_gt_dataset(
        data_dir=args.data_dir,
        out=args.out,
        image_dir=args.image_dir,
        patch_size=args.patch_size,
        no_food_per_instance=args.no_food_per_instance,
        seed=args.seed,
    )
    print(json.dumps(report.__dict__, indent=2))


if __name__ == "__main__":
    main()

