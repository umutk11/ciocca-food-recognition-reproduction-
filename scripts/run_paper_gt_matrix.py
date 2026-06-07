from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foodrec.paper import APPROACHES, CLASSIFIERS, PAPER_DESCRIPTORS, PATCH_SIZE
from foodrec.prepare import build_gt_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the GT-only Table III matrix.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/paper_gt_matrix"))
    parser.add_argument("--image-dir", default="original")
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    parser.add_argument("--no-food-per-instance", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--descriptors", nargs="+", default=list(PAPER_DESCRIPTORS))
    parser.add_argument("--classifiers", nargs="+", default=list(CLASSIFIERS))
    parser.add_argument("--approaches", nargs="+", default=list(APPROACHES))
    parser.add_argument("--cnn128-model", type=Path, default=None)
    parser.add_argument("--bocfr-codebook", type=Path, default=None)
    args = parser.parse_args()

    prepared = args.out / "prepared_gt"
    build_gt_dataset(
        data_dir=args.data_dir,
        out=prepared,
        image_dir=args.image_dir,
        patch_size=args.patch_size,
        no_food_per_instance=args.no_food_per_instance,
        seed=args.seed,
    )

    summary: list[dict[str, object]] = []
    script = Path(__file__).with_name("train_eval_gt.py")
    for descriptor in args.descriptors:
        for classifier in args.classifiers:
            for approach in args.approaches:
                row_out = args.out / "rows" / f"{classifier}_{approach}_{descriptor}"
                cmd = [
                    sys.executable,
                    str(script),
                    "--prepared-dir",
                    str(prepared),
                    "--out",
                    str(row_out),
                    "--descriptor",
                    descriptor,
                    "--classifier",
                    classifier,
                    "--approach",
                    approach,
                    "--patch-size",
                    str(args.patch_size),
                    "--no-food-per-instance",
                    str(args.no_food_per_instance),
                    "--batch-size",
                    str(args.batch_size),
                    "--device",
                    args.device,
                ]
                if args.cnn128_model is not None:
                    cmd.extend(["--cnn128-model", str(args.cnn128_model)])
                if args.bocfr_codebook is not None:
                    cmd.extend(["--bocfr-codebook", str(args.bocfr_codebook)])
                proc = subprocess.run(cmd, text=True, capture_output=True)
                item: dict[str, object] = {
                    "descriptor": descriptor,
                    "classifier": classifier,
                    "approach": approach,
                    "returncode": proc.returncode,
                    "out": str(row_out),
                }
                metrics_path = row_out / "metrics.json"
                if metrics_path.exists():
                    item["report"] = json.loads(metrics_path.read_text(encoding="utf-8"))
                if proc.returncode != 0:
                    item["error"] = (proc.stderr or proc.stdout)[-4000:]
                summary.append(item)
                (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
