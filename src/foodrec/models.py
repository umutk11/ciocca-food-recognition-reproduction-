from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from .paper import KNN_K


@dataclass
class PaperClassifier:
    estimator: object
    encoder: LabelEncoder
    best_params: dict[str, object]

    @property
    def labels(self) -> list[str]:
        return self.encoder.classes_.tolist()

    def predict(self, x: np.ndarray) -> list[str]:
        pred = self.estimator.predict(x)
        return self.encoder.inverse_transform(pred).tolist()

    def predict_proba(self, x: np.ndarray, target_labels: list[str]) -> np.ndarray:
        raw = self.estimator.predict_proba(x)
        out = np.zeros((len(x), len(target_labels)), dtype=np.float32)
        class_to_col = {label: i for i, label in enumerate(self.encoder.classes_.tolist())}
        for j, label in enumerate(target_labels):
            col = class_to_col.get(label)
            if col is not None:
                out[:, j] = raw[:, col]
        return out


def train_knn(x: np.ndarray, y: list[str], k: int = KNN_K) -> PaperClassifier:
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    estimator = KNeighborsClassifier(n_neighbors=k)
    estimator.fit(x, y_encoded)
    return PaperClassifier(estimator=estimator, encoder=encoder, best_params={"k": k})


def _parse_gamma(value: str) -> str | float:
    if value in {"scale", "auto"}:
        return value
    return float(value)


def train_rbf_svm_cv(
    x: np.ndarray,
    y: list[str],
    c_grid: list[float],
    gamma_grid: list[str],
    cv_folds: int = 3,
    n_jobs: int = 1,
    cache_size_mb: float = 200.0,
) -> PaperClassifier:
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    counts = np.bincount(y_encoded)
    min_count = int(np.min(counts)) if len(counts) else 0
    parsed_gamma = [_parse_gamma(gamma) for gamma in gamma_grid]
    if min_count >= 2 and cv_folds >= 2:
        folds = min(cv_folds, min_count)
        base = SVC(kernel="rbf", probability=True, cache_size=cache_size_mb)
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=7)
        search = GridSearchCV(
            base,
            param_grid={"C": c_grid, "gamma": parsed_gamma},
            scoring="accuracy",
            cv=cv,
            n_jobs=n_jobs,
        )
        search.fit(x, y_encoded)
        estimator = search.best_estimator_
        best_params = dict(search.best_params_)
    else:
        estimator = SVC(kernel="rbf", probability=True, C=c_grid[0], gamma=parsed_gamma[0], cache_size=cache_size_mb)
        estimator.fit(x, y_encoded)
        best_params = {"C": c_grid[0], "gamma": parsed_gamma[0], "cv": "skipped"}
    return PaperClassifier(estimator=estimator, encoder=encoder, best_params=best_params)


def train_rbf_svm_fixed(
    x: np.ndarray,
    y: list[str],
    c: float = 1.0,
    gamma: str = "scale",
    probability: bool = True,
    cache_size_mb: float = 200.0,
) -> PaperClassifier:
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    parsed_gamma = _parse_gamma(gamma)
    estimator = SVC(kernel="rbf", probability=probability, C=c, gamma=parsed_gamma, cache_size=cache_size_mb)
    estimator.fit(x, y_encoded)
    return PaperClassifier(estimator=estimator, encoder=encoder, best_params={"C": c, "gamma": parsed_gamma, "cv": "disabled", "probability": probability, "cache_size_mb": cache_size_mb})
