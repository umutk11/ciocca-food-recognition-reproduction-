from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foodrec.descriptors import DescriptorExtractor
from foodrec.metrics import food_maa, food_sa, strict_tray_accuracy, tray_accuracy
from foodrec.models import PaperClassifier, train_knn, train_rbf_svm_cv, train_rbf_svm_fixed
from foodrec.paper import APPROACHES, CLASSIFIERS, DESCRIPTORS, NO_FOOD_LABEL, PATCH_SIZE
from foodrec.prepare import build_gt_dataset


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_predictions(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["tray_id", "instance_id", "label", "prediction"])
        writer.writeheader()
        writer.writerows(rows)


def ensure_prepared(args: argparse.Namespace) -> Path:
    if args.prepared_dir is not None:
        return args.prepared_dir
    if args.data_dir is None:
        raise ValueError("Pass either --prepared-dir or --data-dir.")
    prepared = args.out / "prepared_gt"
    needed = [prepared / "global_manifest.csv", prepared / "patch_manifest.csv", prepared / "labels.json"]
    if args.rebuild_prepared or not all(path.exists() for path in needed):
        build_gt_dataset(
            data_dir=args.data_dir,
            out=prepared,
            image_dir=args.image_dir,
            patch_size=args.patch_size,
            no_food_per_instance=args.no_food_per_instance,
            seed=args.seed,
        )
    return prepared


def load_labels(prepared: Path) -> list[str]:
    return json.loads((prepared / "labels.json").read_text(encoding="utf-8"))


def row_paths(base: Path, rows: list[dict[str, str]]) -> list[str]:
    return [(base / row["path"]).as_posix() for row in rows]


def extract_features(
    prepared: Path,
    rows: list[dict[str, str]],
    descriptor: str,
    args: argparse.Namespace,
    cache_name: str,
) -> np.ndarray:
    cache_root = args.feature_cache_dir if args.feature_cache_dir is not None else args.out
    cache = cache_root / f"features_{cache_name}_{descriptor}.npz"
    paths = np.array(row_paths(prepared, rows))
    if cache.exists():
        loaded = np.load(cache)
        if np.array_equal(loaded["paths"], paths):
            return loaded["x"].astype(np.float32)
    extractor = DescriptorExtractor(
        descriptor,
        device=args.device,
        cnn128_model=args.cnn128_model,
        bocfr_codebook=args.bocfr_codebook,
    )
    parts: list[np.ndarray] = []
    for start in tqdm(range(0, len(rows), args.batch_size), desc=f"{descriptor}:{cache_name}"):
        batch_rows = rows[start : start + args.batch_size]
        images = [Image.open(prepared / row["path"]).convert("RGB") for row in batch_rows]
        parts.append(extractor.extract(images, batch_size=args.batch_size))
    x = np.concatenate(parts, axis=0) if parts else np.empty((0, 0), dtype=np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=x, paths=paths)
    return x.astype(np.float32)


def train_classifier(kind: str, x: np.ndarray, y: list[str], args: argparse.Namespace) -> PaperClassifier:
    if kind == "knn":
        return train_knn(x, y, k=args.knn_k)
    if kind == "svm":
        if args.svm_no_cv:
            return train_rbf_svm_fixed(
                x,
                y,
                c=args.svm_fixed_c,
                gamma=args.svm_fixed_gamma,
                probability=args.svm_probability,
                cache_size_mb=args.svm_cache_size_mb,
            )
        return train_rbf_svm_cv(
            x,
            y,
            c_grid=args.svm_c_grid,
            gamma_grid=args.svm_gamma_grid,
            cv_folds=args.svm_cv_folds,
            n_jobs=args.svm_n_jobs,
            cache_size_mb=args.svm_cache_size_mb,
        )
    raise ValueError(f"Unknown classifier {kind}.")


def save_model(path: Path, model: PaperClassifier) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "estimator": model.estimator,
            "encoder": model.encoder,
            "best_params": model.best_params,
        },
        path,
    )


def choose_from_probs(probs: np.ndarray, labels: list[str]) -> list[str]:
    if len(labels) == 0:
        return []
    return [labels[int(i)] for i in np.argmax(probs, axis=1)]


def aggregate_patch_outputs(
    rows: list[dict[str, str]],
    probs: np.ndarray | None,
    patch_pred: list[str],
    food_labels: list[str],
) -> tuple[list[str], list[str], list[str], np.ndarray, list[str]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row["instance_id"]].append(i)

    tray_ids: list[str] = []
    y_true: list[str] = []
    instance_ids: list[str] = []
    majority_pred: list[str] = []
    local_probs: list[np.ndarray] = []
    for instance_id in sorted(grouped):
        idx = grouped[instance_id]
        first = rows[idx[0]]
        tray_ids.append(first["tray_id"])
        y_true.append(first["label"])
        instance_ids.append(instance_id)
        votes = Counter(patch_pred[i] for i in idx)
        majority_pred.append(votes.most_common(1)[0][0])
        if probs is not None:
            mean_prob = np.mean(probs[idx], axis=0)
            total = float(np.sum(mean_prob))
            local_probs.append(mean_prob / max(total, 1e-12))
    local = np.stack(local_probs).astype(np.float32) if local_probs else np.empty((0, len(food_labels)), dtype=np.float32)
    return tray_ids, y_true, instance_ids, local, majority_pred


def run(args: argparse.Namespace) -> dict[str, object]:
    prepared = ensure_prepared(args)
    food_labels = load_labels(prepared)
    global_rows = read_manifest(prepared / "global_manifest.csv")
    patch_rows = read_manifest(prepared / "patch_manifest.csv")
    train_global = [row for row in global_rows if row["split"] == "train"]
    test_global = sorted(
        [row for row in global_rows if row["split"] == "test" and row["kind"] == "food"],
        key=lambda row: row["instance_id"],
    )
    train_patch = [row for row in patch_rows if row["split"] == "train"]
    test_patch = sorted(
        [row for row in patch_rows if row["split"] == "test" and row["kind"] == "food"],
        key=lambda row: (row["instance_id"], int(row["patch_index"])),
    )

    global_model = None
    patch_model = None
    global_probs = None
    patch_probs = None
    patch_majority = None
    tray_ids = [row["tray_id"] for row in test_global]
    instance_ids = [row["instance_id"] for row in test_global]
    y_true = [row["label"] for row in test_global]

    if args.approach in {"global", "sum", "product"}:
        x_train_global = extract_features(prepared, train_global, args.descriptor, args, "global_train")
        x_test_global = extract_features(prepared, test_global, args.descriptor, args, "global_test")
        global_model = train_classifier(args.classifier, x_train_global, [row["label"] for row in train_global], args)
        save_model(args.out / "models" / f"{args.classifier}_global_{args.descriptor}.joblib", global_model)
        global_probs = global_model.predict_proba(x_test_global, food_labels)

    if args.approach in {"patch", "sum", "product"}:
        x_train_patch = extract_features(prepared, train_patch, args.descriptor, args, "patch_train")
        x_test_patch = extract_features(prepared, test_patch, args.descriptor, args, "patch_test")
        patch_model = train_classifier(args.classifier, x_train_patch, [row["label"] for row in train_patch], args)
        save_model(args.out / "models" / f"{args.classifier}_patch_{args.descriptor}.joblib", patch_model)
        patch_probs_raw = patch_model.predict_proba(x_test_patch, food_labels) if args.approach in {"sum", "product"} else None
        patch_pred = patch_model.predict(x_test_patch)
        patch_tray_ids, patch_true, patch_instance_ids, patch_probs, patch_majority = aggregate_patch_outputs(
            test_patch,
            patch_probs_raw,
            patch_pred,
            food_labels,
        )
        if patch_instance_ids != instance_ids:
            raise ValueError("Patch and global test instance order differ.")
        tray_ids = patch_tray_ids
        y_true = patch_true

    if args.approach == "global":
        y_pred = choose_from_probs(global_probs, food_labels)
    elif args.approach == "patch":
        y_pred = patch_majority
    elif args.approach == "sum":
        y_pred = choose_from_probs(global_probs + patch_probs, food_labels)
    elif args.approach == "product":
        y_pred = choose_from_probs(global_probs * patch_probs, food_labels)
    else:
        raise ValueError(f"Unknown approach {args.approach}.")

    metrics = {
        "food_sa": food_sa(y_true, y_pred),
        "food_maa": food_maa(y_true, y_pred, food_labels),
        "tray_accuracy": tray_accuracy(tray_ids, y_true, y_pred),
        "strict_tray_accuracy": strict_tray_accuracy(tray_ids, y_true, y_pred),
        "test_instances": len(y_true),
        "test_trays": len(set(tray_ids)),
        "descriptor": args.descriptor,
        "classifier": args.classifier,
        "approach": args.approach,
        "patch_size": args.patch_size,
        "no_food_per_instance": args.no_food_per_instance,
    }
    report = {
        "metrics": metrics,
        "best_params": {
            "global": global_model.best_params if global_model is not None else None,
            "patch": patch_model.best_params if patch_model is not None else None,
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_predictions(
        args.out / "predictions.csv",
        [
            {"tray_id": tray_id, "instance_id": instance_id, "label": truth, "prediction": pred}
            for tray_id, instance_id, truth, pred in zip(tray_ids, instance_ids, y_true, y_pred)
        ],
    )
    return report


def append_tested_metrics(path: Path | None, args: argparse.Namespace, report: dict[str, object]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = report["metrics"]
    params = report["best_params"]
    target_lines: list[str] = []
    if args.target_food_sa is not None and args.target_food_maa is not None and args.target_tray_accuracy is not None:
        deltas = {
            "food_sa": float(metrics["food_sa"]) - args.target_food_sa,
            "food_maa": float(metrics["food_maa"]) - args.target_food_maa,
            "tray_accuracy": float(metrics["tray_accuracy"]) - args.target_tray_accuracy,
        }
        abs_sum = sum(abs(value) for value in deltas.values())
        target_lines = [
            (
                "target="
                f"food_sa={args.target_food_sa:.12f}, "
                f"food_maa={args.target_food_maa:.12f}, "
                f"tray_accuracy={args.target_tray_accuracy:.12f}"
            ),
            (
                "delta_to_target="
                f"food_sa={deltas['food_sa']:.12f}, "
                f"food_maa={deltas['food_maa']:.12f}, "
                f"tray_accuracy={deltas['tray_accuracy']:.12f}, "
                f"abs_sum={abs_sum:.12f}"
            ),
        ]
    lines = [
        f"[{datetime.now().isoformat(timespec='seconds')}]",
        f"out={args.out}",
        f"prepared_dir={args.prepared_dir}",
        f"data_dir={args.data_dir}",
        f"descriptor={args.descriptor}",
        f"classifier={args.classifier}",
        f"approach={args.approach}",
        f"patch_size={args.patch_size}",
        f"no_food_per_instance={args.no_food_per_instance}",
        f"seed={args.seed}",
        f"batch_size={args.batch_size}",
        f"device={args.device}",
        f"feature_cache_dir={args.feature_cache_dir}",
        f"svm_no_cv={args.svm_no_cv}",
        f"svm_fixed_c={args.svm_fixed_c}",
        f"svm_fixed_gamma={args.svm_fixed_gamma}",
        f"svm_probability={args.svm_probability}",
        f"svm_cache_size_mb={args.svm_cache_size_mb}",
        f"svm_c_grid={args.svm_c_grid}",
        f"svm_gamma_grid={args.svm_gamma_grid}",
        f"best_params={json.dumps(params, sort_keys=True)}",
        (
            "metrics="
            f"food_sa={metrics['food_sa']:.12f}, "
            f"food_maa={metrics['food_maa']:.12f}, "
            f"tray_accuracy={metrics['tray_accuracy']:.12f}, "
            f"strict_tray_accuracy={metrics['strict_tray_accuracy']:.12f}, "
            f"test_instances={metrics['test_instances']}, "
            f"test_trays={metrics['test_trays']}"
        ),
        *target_lines,
        "",
    ]
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate one GT-only Table III row.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--prepared-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--descriptor", choices=DESCRIPTORS, required=True)
    parser.add_argument("--classifier", choices=CLASSIFIERS, required=True)
    parser.add_argument("--approach", choices=APPROACHES, required=True)
    parser.add_argument("--image-dir", default="original")
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    parser.add_argument("--no-food-per-instance", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rebuild-prepared", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--feature-cache-dir", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--knn-k", type=int, default=3)
    parser.add_argument("--svm-no-cv", action="store_true")
    parser.add_argument("--svm-fixed-c", type=float, default=1.0)
    parser.add_argument("--svm-fixed-gamma", default="scale")
    parser.add_argument("--svm-probability", action="store_true", default=True)
    parser.add_argument("--svm-no-probability", action="store_false", dest="svm_probability")
    parser.add_argument("--svm-cache-size-mb", type=float, default=200.0)
    parser.add_argument("--svm-c-grid", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--svm-gamma-grid", nargs="+", default=["scale", "auto"])
    parser.add_argument("--svm-cv-folds", type=int, default=3)
    parser.add_argument("--svm-n-jobs", type=int, default=1)
    parser.add_argument("--cnn128-model", type=Path, default=None)
    parser.add_argument("--bocfr-codebook", type=Path, default=None)
    parser.add_argument("--tested-metrics-log", type=Path, default=None)
    parser.add_argument("--target-food-sa", type=float, default=None)
    parser.add_argument("--target-food-maa", type=float, default=None)
    parser.add_argument("--target-tray-accuracy", type=float, default=None)
    args = parser.parse_args()

    report = run(args)
    append_tested_metrics(args.tested_metrics_log, args, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
