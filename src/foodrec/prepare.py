from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from .dataset import FoodInstance, group_polygons_by_tray, load_instances, load_labels, resolve_tray_image, slugify_label
from .paper import NO_FOOD_LABEL, PATCH_SIZE
from .regions import masked_crop, non_overlapping_patches, polygon_bbox, random_background_crop, save_image


@dataclass(frozen=True)
class BuildReport:
    labels: int
    instances: int
    global_rows: int
    patch_rows: int
    missing_images: int


def _write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_row_image(out: Path, rel: Path, image: Image.Image) -> str:
    save_image(out / rel, image)
    return rel.as_posix()


def build_gt_dataset(
    data_dir: Path,
    out: Path,
    image_dir: str = "original",
    patch_size: int = PATCH_SIZE,
    no_food_per_instance: int = 1,
    seed: int = 7,
) -> BuildReport:
    out.mkdir(parents=True, exist_ok=True)
    labels = load_labels(data_dir)
    label_to_slug = {label: slugify_label(i, label) for i, label in enumerate(labels)}
    (out / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")

    instances = load_instances(data_dir)
    polygons_by_tray = group_polygons_by_tray(instances)
    global_rows: list[dict[str, str]] = []
    patch_rows: list[dict[str, str]] = []
    missing: list[str] = []
    rng = np.random.default_rng(seed)
    last_tray_id: str | None = None
    last_image: Image.Image | None = None

    def get_image(tray_id: str) -> Image.Image | None:
        nonlocal last_tray_id, last_image
        if tray_id == last_tray_id and last_image is not None:
            return last_image
        path = resolve_tray_image(data_dir, tray_id, image_dir=image_dir)
        if path is None:
            return None
        last_image = Image.open(path).convert("RGB")
        last_tray_id = tray_id
        return last_image

    for item in tqdm(instances, desc="gt dataset"):
        image = get_image(item.tray_id)
        if image is None:
            missing.append(item.tray_id)
            continue
        label_slug = label_to_slug[item.label]
        instance_id = item.instance_id
        crop = masked_crop(image, item.polygon)
        rel = Path("global") / item.split / label_slug / f"{instance_id}.jpg"
        global_rows.append(
            {
                "split": item.split,
                "tray_id": item.tray_id,
                "instance_id": instance_id,
                "label": item.label,
                "kind": "food",
                "path": _save_row_image(out, rel, crop),
            }
        )
        for patch_index, patch in enumerate(non_overlapping_patches(crop, patch_size)):
            rel_patch = Path("patch") / item.split / label_slug / f"{instance_id}_{patch_index:03d}.jpg"
            patch_rows.append(
                {
                    "split": item.split,
                    "tray_id": item.tray_id,
                    "instance_id": instance_id,
                    "patch_index": str(patch_index),
                    "label": item.label,
                    "kind": "food",
                    "path": _save_row_image(out, rel_patch, patch),
                }
            )
        if item.split != "train":
            continue
        left, top, right, bottom = polygon_bbox(item.polygon, *image.size)
        roi_size = (right - left, bottom - top)
        for bg_index in range(no_food_per_instance):
            bg = random_background_crop(image, polygons_by_tray[item.tray_id], roi_size, rng)
            if bg is not None:
                rel_bg = Path("global") / "train" / NO_FOOD_LABEL / f"{instance_id}_bg{bg_index:02d}.jpg"
                global_rows.append(
                    {
                        "split": "train",
                        "tray_id": item.tray_id,
                        "instance_id": f"{instance_id}_bg{bg_index:02d}",
                        "label": NO_FOOD_LABEL,
                        "kind": "no_food",
                        "path": _save_row_image(out, rel_bg, bg),
                    }
                )
            bg_patch = random_background_crop(image, polygons_by_tray[item.tray_id], (patch_size, patch_size), rng)
            if bg_patch is not None:
                rel_bg_patch = Path("patch") / "train" / NO_FOOD_LABEL / f"{instance_id}_bg{bg_index:02d}.jpg"
                patch_rows.append(
                    {
                        "split": "train",
                        "tray_id": item.tray_id,
                        "instance_id": f"{instance_id}_bg{bg_index:02d}",
                        "patch_index": "0",
                        "label": NO_FOOD_LABEL,
                        "kind": "no_food",
                        "path": _save_row_image(out, rel_bg_patch, bg_patch),
                    }
                )

    _write_csv(
        out / "global_manifest.csv",
        global_rows,
        ["split", "tray_id", "instance_id", "label", "kind", "path"],
    )
    _write_csv(
        out / "patch_manifest.csv",
        patch_rows,
        ["split", "tray_id", "instance_id", "patch_index", "label", "kind", "path"],
    )
    if missing:
        (out / "missing_images.csv").write_text("tray_id\n" + "\n".join(sorted(set(missing))), encoding="utf-8")
    report = BuildReport(
        labels=len(labels),
        instances=len(instances),
        global_rows=len(global_rows),
        patch_rows=len(patch_rows),
        missing_images=len(set(missing)),
    )
    (out / "build_report.json").write_text(json.dumps(report.__dict__, indent=2), encoding="utf-8")
    return report
