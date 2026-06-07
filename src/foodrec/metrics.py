from __future__ import annotations

from collections import defaultdict

import numpy as np


def food_sa(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    return float(np.mean([truth == pred for truth, pred in zip(y_true, y_pred)]))


def food_maa(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    values = []
    for label in labels:
        idx = [i for i, truth in enumerate(y_true) if truth == label]
        if idx:
            values.append(np.mean([y_pred[i] == label for i in idx]))
    return float(np.mean(values)) if values else 0.0


def tray_accuracy(tray_ids: list[str], y_true: list[str], y_pred: list[str]) -> float:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for tray_id, truth, pred in zip(tray_ids, y_true, y_pred):
        grouped[tray_id].append(truth == pred)
    if not grouped:
        return 0.0
    return float(np.mean([np.mean(items) for items in grouped.values()]))


def strict_tray_accuracy(tray_ids: list[str], y_true: list[str], y_pred: list[str]) -> float:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for tray_id, truth, pred in zip(tray_ids, y_true, y_pred):
        grouped[tray_id].append(truth == pred)
    if not grouped:
        return 0.0
    return float(np.mean([all(items) for items in grouped.values()]))
