from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .paper import DESCRIPTOR_DIMS


def _rgb_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def _gray_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(x))
    return x / max(norm, 1e-12)


def _check_dim(name: str, x: np.ndarray) -> np.ndarray:
    expected = DESCRIPTOR_DIMS[name]
    if x.shape[-1] != expected:
        raise ValueError(f"{name} returned {x.shape[-1]} dims, expected {expected}.")
    return x.astype(np.float32, copy=False)


def hist_rgb(image: Image.Image) -> np.ndarray:
    arr = (_rgb_array(image) * 255.0).astype(np.uint8)
    parts = [np.histogram(arr[:, :, c], bins=256, range=(0, 256))[0] for c in range(3)]
    return _l2(np.concatenate(parts))


def gabor_descriptor(image: Image.Image) -> np.ndarray:
    from skimage.filters import gabor

    gray = _gray_array(image)
    values: list[float] = []
    frequencies = (0.05, 0.10, 0.20, 0.40)
    orientations = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
    for frequency in frequencies:
        for theta in orientations:
            real, imag = gabor(gray, frequency=frequency, theta=theta)
            mag = np.hypot(real, imag)
            values.extend([float(np.mean(mag)), float(np.std(mag))])
    return _l2(np.array(values, dtype=np.float32))


def opponent_gabor_descriptor(image: Image.Image) -> np.ndarray:
    from skimage.filters import gabor

    arr = _rgb_array(image)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    channels = [
        r,
        g,
        b,
        np.abs(r - g),
        np.abs(r - b),
        np.abs(g - b),
        (r + g) / 2.0,
        (r + b) / 2.0,
        (g + b) / 2.0,
        (r + g + b) / 3.0,
        np.abs(r - (g + b) / 2.0),
    ]
    values: list[float] = []
    frequencies = (0.08, 0.16, 0.32)
    orientations = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
    for channel in channels:
        for frequency in frequencies:
            for theta in orientations:
                real, imag = gabor(channel, frequency=frequency, theta=theta)
                mag = np.hypot(real, imag)
                values.extend([float(np.mean(mag)), float(np.std(mag))])
    return _l2(np.array(values, dtype=np.float32))


def lcc_descriptor(image: Image.Image) -> np.ndarray:
    import cv2

    arr = _rgb_array(image)
    local_mean = cv2.GaussianBlur(arr, ksize=(0, 0), sigmaX=5.0, sigmaY=5.0)
    dot = np.sum(arr * local_mean, axis=2)
    norms = np.linalg.norm(arr, axis=2) * np.linalg.norm(local_mean, axis=2)
    angles = np.arccos(np.clip(dot / np.maximum(norms, 1e-12), -1.0, 1.0))
    hist, _ = np.histogram(angles, bins=256, range=(0.0, np.pi))
    return _l2(hist)


def _moment_values(x: np.ndarray) -> tuple[float, float, float]:
    x = x.reshape(-1).astype(np.float64)
    mean = float(np.mean(x))
    std = float(np.std(x))
    if std <= 1e-12:
        return mean, std, 0.0
    skew = float(np.mean(((x - mean) / std) ** 3))
    return mean, std, skew


def chromaticity_moments(image: Image.Image) -> np.ndarray:
    arr = _rgb_array(image)
    s = np.sum(arr, axis=2) + 1e-12
    r = arr[:, :, 0] / s
    g = arr[:, :, 1] / s
    b = arr[:, :, 2] / s
    values: list[float] = []
    for channel in (r, g, b):
        values.extend(_moment_values(channel))
    values.append(float(np.mean((r - np.mean(r)) * (g - np.mean(g)))))
    return _l2(np.array(values[:10], dtype=np.float32))


def cwt_descriptor(image: Image.Image) -> np.ndarray:
    try:
        import dtcwt
    except ImportError as exc:
        raise ImportError("cwt needs the dtcwt package for the dual-tree complex wavelet transform.") from exc

    gray = _gray_array(image)
    transform = dtcwt.Transform2d()
    coeffs = transform.forward(gray, nlevels=4)
    values: list[float] = []
    for highpass in coeffs.highpasses[:4]:
        mag = np.abs(highpass)
        values.extend([float(np.mean(mag)), float(np.std(mag))])
    return _l2(np.array(values, dtype=np.float32))


def cedd_descriptor(image: Image.Image) -> np.ndarray:
    import cv2

    arr = (_rgb_array(image) * 255.0).astype(np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0].astype(np.int32)
    sat = hsv[:, :, 1].astype(np.int32)
    val = hsv[:, :, 2].astype(np.int32)
    color_bin = np.clip(hue // 8, 0, 23)
    color_bin = np.where(sat < 32, np.clip(val // 11, 0, 23), color_bin)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    angle = (np.arctan2(gy, gx) + np.pi) % np.pi
    texture_bin = np.zeros_like(color_bin)
    strong = mag > np.percentile(mag, 65)
    texture_bin[strong & (angle < np.pi / 8)] = 1
    texture_bin[strong & (angle >= np.pi / 8) & (angle < 3 * np.pi / 8)] = 2
    texture_bin[strong & (angle >= 3 * np.pi / 8) & (angle < 5 * np.pi / 8)] = 3
    texture_bin[strong & (angle >= 5 * np.pi / 8) & (angle < 7 * np.pi / 8)] = 4
    texture_bin[strong & (angle >= 7 * np.pi / 8)] = 5

    hist = np.zeros((6, 24), dtype=np.float32)
    for t in range(6):
        selected = color_bin[texture_bin == t]
        if selected.size:
            hist[t] = np.bincount(selected.reshape(-1), minlength=24)[:24]
    return _l2(hist.reshape(-1))


def lbp_descriptor(image: Image.Image) -> np.ndarray:
    from skimage.feature import local_binary_pattern

    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    values: list[np.ndarray] = []
    for c in range(3):
        lbp = local_binary_pattern(arr[:, :, c], P=16, R=2, method="uniform")
        hist, _ = np.histogram(lbp, bins=18, range=(0, 18))
        values.append(hist.astype(np.float32))
    return _l2(np.concatenate(values))


@dataclass
class DescriptorExtractor:
    name: str
    device: str = "auto"
    cnn128_model: Path | None = None
    bocfr_codebook: Path | None = None

    def __post_init__(self) -> None:
        if self.name not in DESCRIPTOR_DIMS:
            raise ValueError(f"Unknown descriptor {self.name}.")
        self._torch_model = None
        self._torch_transform = None
        self._bocfr_model = None
        self._bocfr_centroids = None
        if self.name == "cnn4096":
            self._init_cnn4096()
        elif self.name == "resnet50":
            self._init_resnet50()
        elif self.name == "efficientnet_b0":
            self._init_efficientnet_b0()
        elif self.name == "mobilenet_v3_large":
            self._init_mobilenet_v3_large()
        elif self.name == "cnn128":
            self._init_cnn128()
        elif self.name == "bocfr":
            self._init_bocfr()

    def _device_obj(self):
        import torch

        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _init_cnn4096(self) -> None:
        import torch
        from torch import nn
        from torchvision import models

        device = self._device_obj()
        weights = models.AlexNet_Weights.IMAGENET1K_V1
        model = models.alexnet(weights=weights)
        model.classifier = nn.Sequential(*list(model.classifier.children())[:-1])
        model.eval().to(device)
        self._torch_model = model
        self._torch_transform = weights.transforms()

    def _init_resnet50(self) -> None:
        from torch import nn
        from torchvision import models

        device = self._device_obj()
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)
        model.fc = nn.Identity()
        model.eval().to(device)
        self._torch_model = model
        self._torch_transform = weights.transforms()

    def _init_efficientnet_b0(self) -> None:
        from torch import nn
        from torchvision import models

        device = self._device_obj()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights)
        model.classifier = nn.Identity()
        model.eval().to(device)
        self._torch_model = model
        self._torch_transform = weights.transforms()

    def _init_mobilenet_v3_large(self) -> None:
        from torch import nn
        from torchvision import models

        device = self._device_obj()
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier = nn.Identity()
        model.eval().to(device)
        self._torch_model = model
        self._torch_transform = weights.transforms()

    def _init_cnn128(self) -> None:
        if self.cnn128_model is None:
            raise ValueError("cnn128 needs --cnn128-model exported from the paper VGG-M 128 network.")
        import torch
        from torchvision import models

        device = self._device_obj()
        self._torch_model = torch.jit.load(str(self.cnn128_model), map_location=device).eval().to(device)
        self._torch_transform = models.AlexNet_Weights.IMAGENET1K_V1.transforms()

    def _init_bocfr(self) -> None:
        if self.bocfr_codebook is None:
            raise ValueError("bocfr needs --bocfr-codebook with 1024 visual words.")
        import torch
        from torch import nn
        from torchvision import models

        loaded = np.load(self.bocfr_codebook)
        centroids = loaded["centroids"] if isinstance(loaded, np.lib.npyio.NpzFile) else loaded
        centroids = np.asarray(centroids, dtype=np.float32)
        if centroids.shape[0] != 1024:
            raise ValueError("BoCFR codebook must contain 1024 visual words.")
        device = self._device_obj()
        weights = models.AlexNet_Weights.IMAGENET1K_V1
        alexnet = models.alexnet(weights=weights)
        self._bocfr_model = nn.Sequential(alexnet.features[0]).eval().to(device)
        self._bocfr_centroids = centroids
        self._torch_transform = weights.transforms()

    def extract(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        if self.name in {"cnn4096", "cnn128", "resnet50", "efficientnet_b0", "mobilenet_v3_large"}:
            return self._extract_torch(images, batch_size)
        if self.name == "bocfr":
            return self._extract_bocfr(images, batch_size)
        funcs = {
            "hist": hist_rgb,
            "gabor": gabor_descriptor,
            "og": opponent_gabor_descriptor,
            "lcc": lcc_descriptor,
            "cm": chromaticity_moments,
            "cwt": cwt_descriptor,
            "cedd": cedd_descriptor,
            "lbp": lbp_descriptor,
        }
        rows = [_check_dim(self.name, funcs[self.name](image)) for image in images]
        return np.stack(rows).astype(np.float32) if rows else np.empty((0, DESCRIPTOR_DIMS[self.name]), dtype=np.float32)

    def _extract_torch(self, images: list[Image.Image], batch_size: int) -> np.ndarray:
        import torch

        device = self._device_obj()
        rows: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = images[start : start + batch_size]
                tensor = torch.stack([self._torch_transform(image.convert("RGB")) for image in batch]).to(device)
                out = self._torch_model(tensor).detach().cpu().numpy().astype(np.float32)
                rows.append(out)
        x = np.concatenate(rows, axis=0) if rows else np.empty((0, DESCRIPTOR_DIMS[self.name]), dtype=np.float32)
        return self._normalize_rows(_check_dim(self.name, x))

    def _extract_bocfr(self, images: list[Image.Image], batch_size: int) -> np.ndarray:
        import torch

        device = self._device_obj()
        centroids = np.asarray(self._bocfr_centroids, dtype=np.float32)
        rows: list[np.ndarray] = []
        with torch.inference_mode():
            for image in images:
                tensor = self._torch_transform(image.convert("RGB")).unsqueeze(0).to(device)
                response = self._bocfr_model(tensor).squeeze(0).detach().cpu().numpy().astype(np.float32)
                local = np.moveaxis(response, 0, -1).reshape(-1, response.shape[0])
                labels = _nearest_centroids(local, centroids)
                hist = np.bincount(labels, minlength=1024).astype(np.float32)
                rows.append(_l2(hist))
        x = np.stack(rows).astype(np.float32) if rows else np.empty((0, 1024), dtype=np.float32)
        return _check_dim(self.name, x)

    @staticmethod
    def _normalize_rows(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(norms, 1e-12)


def _nearest_centroids(x: np.ndarray, centroids: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    labels = np.empty((x.shape[0],), dtype=np.int64)
    centroid_norms = np.sum(centroids * centroids, axis=1)
    for start in range(0, x.shape[0], chunk_size):
        chunk = x[start : start + chunk_size]
        distances = np.sum(chunk * chunk, axis=1, keepdims=True) + centroid_norms[None, :] - 2.0 * chunk @ centroids.T
        labels[start : start + len(chunk)] = np.argmin(distances, axis=1)
    return labels
