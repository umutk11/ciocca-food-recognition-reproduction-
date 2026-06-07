from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .matlab import collect_strings, load_annotations_map, parse_first_variable


@dataclass(frozen=True)
class FoodInstance:
    split: str
    tray_id: str
    instance_index: int
    label: str
    polygon: list[tuple[float, float]]

    @property
    def instance_id(self) -> str:
        return f"{self.tray_id}_{self.instance_index:02d}"


def slugify_label(index: int, label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return f"{index:02d}_{slug}"


def load_split(root: Path, filename: str) -> set[str]:
    return {Path(name).stem for name in collect_strings(parse_first_variable(root / filename))}


def load_labels(root: Path) -> list[str]:
    return collect_strings(parse_first_variable(root / "final_food_list.mat"))


def resolve_tray_image(root: Path, tray_id: str, image_dir: str = "original") -> Path | None:
    base = root / image_dir
    candidates = [
        base / f"{tray_id}.jpg",
        base / f"{tray_id}.JPG",
        root / f"{tray_id}.jpg",
        root / f"{tray_id}.JPG",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(base.glob(f"{tray_id}*.jpg")) + sorted(base.glob(f"{tray_id}*.JPG"))
    return matches[0] if matches else None


def _as_label(value: Any) -> str:
    strings = collect_strings(value)
    if strings:
        return strings[0]
    raise ValueError(f"Could not decode label from {value!r}")


def _as_polygon(value: Any) -> list[tuple[float, float]]:
    numbers: list[float] = []

    def walk(item: Any) -> None:
        if isinstance(item, (int, float)):
            numbers.append(float(item))
        elif isinstance(item, list):
            for child in item:
                walk(child)
        elif isinstance(item, dict):
            if "values" in item:
                walk(item["values"])
            elif "fields" in item:
                walk(item["fields"])

    walk(value)
    if len(numbers) < 6 or len(numbers) % 2:
        raise ValueError(f"Invalid polygon with {len(numbers)} coordinates.")
    return [(numbers[i], numbers[i + 1]) for i in range(0, len(numbers), 2)]


def load_instances(root: Path) -> list[FoodInstance]:
    train = load_split(root, "TrainingSet.mat")
    test = load_split(root, "TestSet.mat")
    allowed = set(load_labels(root))
    keys, values = load_annotations_map(root / "annotations.mat")
    instances: list[FoodInstance] = []
    for tray_id_raw, table in zip(keys, values):
        tray_id = Path(tray_id_raw).stem
        split = "train" if tray_id in train else "test" if tray_id in test else "ignored"
        if split == "ignored":
            continue
        n_rows = int(table["dims"][0])
        flat = table["values"]
        labels_column = flat[n_rows : 2 * n_rows]
        polygons_column = flat[4 * n_rows : 5 * n_rows]
        for idx, (label_value, polygon_value) in enumerate(zip(labels_column, polygons_column)):
            label = _as_label(label_value)
            if label not in allowed:
                continue
            instances.append(
                FoodInstance(
                    split=split,
                    tray_id=tray_id,
                    instance_index=idx,
                    label=label,
                    polygon=_as_polygon(polygon_value),
                )
            )
    return instances


def group_polygons_by_tray(instances: list[FoodInstance]) -> dict[str, list[list[tuple[float, float]]]]:
    grouped: dict[str, list[list[tuple[float, float]]]] = {}
    for item in instances:
        grouped.setdefault(item.tray_id, []).append(item.polygon)
    return grouped

