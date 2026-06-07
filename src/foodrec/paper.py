from __future__ import annotations

NO_FOOD_LABEL = "__no_food__"

PATCH_SIZE = 140
KNN_K = 3

APPROACHES = ("global", "patch", "sum", "product")
CLASSIFIERS = ("knn", "svm")

PAPER_DESCRIPTOR_DIMS = {
    "lbp": 54,
    "cedd": 144,
    "hist": 768,
    "gabor": 32,
    "og": 264,
    "lcc": 256,
    "cm": 10,
    "cwt": 8,
    "cnn128": 128,
    "cnn4096": 4096,
    "bocfr": 1024,
}

MODERN_DESCRIPTOR_DIMS = {
    "resnet50": 2048,
    "efficientnet_b0": 1280,
    "mobilenet_v3_large": 960,
}

DESCRIPTOR_DIMS = {
    **PAPER_DESCRIPTOR_DIMS,
    **MODERN_DESCRIPTOR_DIMS,
}

PAPER_DESCRIPTORS = tuple(PAPER_DESCRIPTOR_DIMS)
MODERN_DESCRIPTORS = tuple(MODERN_DESCRIPTOR_DIMS)
DESCRIPTORS = tuple(DESCRIPTOR_DIMS)
