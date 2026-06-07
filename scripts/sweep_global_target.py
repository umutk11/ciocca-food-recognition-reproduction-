from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foodrec.metrics import food_maa, food_sa, strict_tray_accuracy, tray_accuracy
from foodrec.models import train_rbf_svm_fixed


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def row_paths(base: Path, rows: list[dict[str, str]]) -> np.ndarray:
    return np.array([(base / row["path"]).as_posix() for row in rows])


def load_cache(path: Path, expected_paths: np.ndarray) -> np.ndarray:
    loaded = np.load(path)
    if not np.array_equal(loaded["paths"], expected_paths):
        raise ValueError(f"{path} does not match the current manifest row order.")
    return loaded["x"].astype(np.float32)


def choose_from_probs(probs: np.ndarray, labels: list[str]) -> list[str]:
    return [labels[int(i)] for i in np.argmax(probs, axis=1)]


def choose_from_decision(model, x: np.ndarray, target_labels: list[str]) -> list[str]:
    scores = model.estimator.decision_function(x)
    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)
    all_labels = model.encoder.classes_.tolist()
    cols = [all_labels.index(label) for label in target_labels if label in all_labels]
    kept_labels = [label for label in target_labels if label in all_labels]
    selected = scores[:, cols]
    return [kept_labels[int(i)] for i in np.argmax(selected, axis=1)]


def write_predictions(path: Path, tray_ids: list[str], instance_ids: list[str], y_true: list[str], y_pred: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["tray_id", "instance_id", "label", "prediction"])
        writer.writeheader()
        for row in zip(tray_ids, instance_ids, y_true, y_pred):
            writer.writerow({"tray_id": row[0], "instance_id": row[1], "label": row[2], "prediction": row[3]})


def append_log(path: Path, args: argparse.Namespace, row_out: Path, c_value: float, gamma: str, report: dict[str, object]) -> None:
    metrics = report["metrics"]
    delta = report["delta_to_target"]
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"[{datetime.now().isoformat(timespec='seconds')}]",
        f"out={row_out}",
        f"prepared_dir={args.prepared_dir}",
        "descriptor=cnn4096",
        "classifier=svm",
        "approach=global",
        f"svm_no_cv=True",
        f"svm_fixed_c={c_value}",
        f"svm_fixed_gamma={gamma}",
        f"decision_labels={args.decision_labels}",
        f"patch_size={args.patch_size}",
        f"no_food_per_instance={args.no_food_per_instance}",
        f"no_food_train_fraction={args.no_food_train_fraction}",
        f"seed={args.seed}",
        f"feature_cache_dir={args.feature_cache_dir}",
        (
            "metrics="
            f"food_sa={metrics['food_sa']:.12f}, "
            f"food_maa={metrics['food_maa']:.12f}, "
            f"tray_accuracy={metrics['tray_accuracy']:.12f}, "
            f"strict_tray_accuracy={metrics['strict_tray_accuracy']:.12f}, "
            f"test_instances={metrics['test_instances']}, "
            f"test_trays={metrics['test_trays']}"
        ),
        (
            "target="
            f"food_sa={args.target_food_sa:.12f}, "
            f"food_maa={args.target_food_maa:.12f}, "
            f"tray_accuracy={args.target_tray_accuracy:.12f}"
        ),
        (
            "delta_to_target="
            f"food_sa={delta['food_sa']:.12f}, "
            f"food_maa={delta['food_maa']:.12f}, "
            f"tray_accuracy={delta['tray_accuracy']:.12f}, "
            f"abs_sum={delta['abs_sum']:.12f}"
        ),
        "",
    ]
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep fixed RBF SVM settings for the GT + CNN4096 + global row.")
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--feature-cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/global_target_sweep"))
    parser.add_argument("--tested-metrics-log", type=Path, default=Path("tested_metrics.txt"))
    parser.add_argument("--c-values", type=float, nargs="+", required=True)
    parser.add_argument("--gamma-values", nargs="+", required=True)
    parser.add_argument("--target-food-sa", type=float, default=0.825)
    parser.add_argument("--target-food-maa", type=float, default=0.644)
    parser.add_argument("--target-tray-accuracy", type=float, default=0.842)
    parser.add_argument("--patch-size", type=int, default=140)
    parser.add_argument("--no-food-per-instance", type=int, default=1)
    parser.add_argument("--no-food-train-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--decision-labels", choices=["food_only", "all"], default="food_only")
    parser.add_argument("--save-models", action="store_true")
    args = parser.parse_args()

    labels = json.loads((args.prepared_dir / "labels.json").read_text(encoding="utf-8"))
    rows = read_manifest(args.prepared_dir / "global_manifest.csv")
    train_rows = [row for row in rows if row["split"] == "train"]
    test_rows = sorted(
        [row for row in rows if row["split"] == "test" and row["kind"] == "food"],
        key=lambda row: row["instance_id"],
    )

    x_train_all = load_cache(args.feature_cache_dir / "features_global_train_cnn4096.npz", row_paths(args.prepared_dir, train_rows))
    x_test = load_cache(args.feature_cache_dir / "features_global_test_cnn4096.npz", row_paths(args.prepared_dir, test_rows))
    if not 0.0 <= args.no_food_train_fraction <= 1.0:
        raise ValueError("--no-food-train-fraction must be between 0 and 1.")
    food_idx = [i for i, row in enumerate(train_rows) if row["kind"] == "food"]
    no_food_idx = [i for i, row in enumerate(train_rows) if row["kind"] == "no_food"]
    rng = np.random.default_rng(args.seed)
    keep_no_food = []
    if args.no_food_train_fraction > 0 and no_food_idx:
        take = int(round(len(no_food_idx) * args.no_food_train_fraction))
        keep_no_food = sorted(rng.choice(no_food_idx, size=take, replace=False).tolist())
    keep_idx = np.array(sorted(food_idx + keep_no_food))
    x_train = x_train_all[keep_idx]
    kept_train_rows = [train_rows[int(i)] for i in keep_idx]
    y_train = [row["label"] for row in kept_train_rows]
    y_true = [row["label"] for row in test_rows]
    tray_ids = [row["tray_id"] for row in test_rows]
    instance_ids = [row["instance_id"] for row in test_rows]

    summary: list[dict[str, object]] = []
    for c_value in args.c_values:
        for gamma in args.gamma_values:
            name = f"c_{str(c_value).replace('.', 'p')}_gamma_{str(gamma).replace('.', 'p')}"
            row_out = args.out / name
            model = train_rbf_svm_fixed(x_train, y_train, c=c_value, gamma=gamma, probability=False)
            if args.decision_labels == "all":
                y_pred = model.predict(x_test)
            else:
                y_pred = choose_from_decision(model, x_test, labels)
            metrics = {
                "food_sa": food_sa(y_true, y_pred),
                "food_maa": food_maa(y_true, y_pred, labels),
                "tray_accuracy": tray_accuracy(tray_ids, y_true, y_pred),
                "strict_tray_accuracy": strict_tray_accuracy(tray_ids, y_true, y_pred),
                "test_instances": len(y_true),
                "test_trays": len(set(tray_ids)),
                "descriptor": "cnn4096",
                "classifier": "svm",
                "approach": "global",
                "patch_size": args.patch_size,
                "no_food_per_instance": args.no_food_per_instance,
                "no_food_train_fraction": args.no_food_train_fraction,
                "train_instances": len(y_train),
                "train_no_food": sum(1 for row in kept_train_rows if row["kind"] == "no_food"),
            }
            delta = {
                "food_sa": metrics["food_sa"] - args.target_food_sa,
                "food_maa": metrics["food_maa"] - args.target_food_maa,
                "tray_accuracy": metrics["tray_accuracy"] - args.target_tray_accuracy,
            }
            delta["abs_sum"] = sum(abs(value) for value in delta.values())
            report = {
                "metrics": metrics,
                "best_params": {"global": model.best_params, "patch": None},
                "target": {
                    "food_sa": args.target_food_sa,
                    "food_maa": args.target_food_maa,
                    "tray_accuracy": args.target_tray_accuracy,
                },
                "delta_to_target": delta,
            }
            row_out.mkdir(parents=True, exist_ok=True)
            (row_out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            write_predictions(row_out / "predictions.csv", tray_ids, instance_ids, y_true, y_pred)
            if args.save_models:
                joblib.dump({"estimator": model.estimator, "encoder": model.encoder, "best_params": model.best_params}, row_out / "model.joblib")
            append_log(args.tested_metrics_log, args, row_out, c_value, gamma, report)
            summary.append({"out": str(row_out), **report})
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps({"out": str(row_out), "metrics": metrics, "delta_to_target": delta}, indent=2))

    best = min(summary, key=lambda item: item["delta_to_target"]["abs_sum"])
    (args.out / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print("BEST")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
