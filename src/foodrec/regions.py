from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def polygon_bbox(points: list[tuple[float, float]], width: int, height: int) -> tuple[int, int, int, int]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    left = max(0, int(min(xs)))
    top = max(0, int(min(ys)))
    right = min(width, int(max(xs)) + 1)
    bottom = min(height, int(max(ys)) + 1)
    return left, top, max(left + 1, right), max(top + 1, bottom)


def polygon_mask(size: tuple[int, int], polygons: list[list[tuple[float, float]]]) -> Image.Image:
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        draw.polygon(polygon, fill=255)
    return mask


def masked_crop(image: Image.Image, polygon: list[tuple[float, float]]) -> Image.Image:
    rgb = image.convert("RGB")
    left, top, right, bottom = polygon_bbox(polygon, *rgb.size)
    crop = rgb.crop((left, top, right, bottom))
    shifted = [(x - left, y - top) for x, y in polygon]
    mask = polygon_mask(crop.size, [shifted])
    black = Image.new("RGB", crop.size, (0, 0, 0))
    return Image.composite(crop, black, mask)


def resize_square(image: Image.Image, size: int, fill: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    image = image.convert("RGB")
    scale = min(size / image.width, size / image.height)
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    resized = image.resize(new_size, Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def non_overlapping_patches(crop: Image.Image, patch_size: int) -> list[Image.Image]:
    crop = crop.convert("RGB")
    patches = []
    for top in range(0, crop.height - patch_size + 1, patch_size):
        for left in range(0, crop.width - patch_size + 1, patch_size):
            patches.append(crop.crop((left, top, left + patch_size, top + patch_size)))
    return patches if patches else [resize_square(crop, patch_size)]


def random_background_crop(
    image: Image.Image,
    forbidden_polygons: list[list[tuple[float, float]]],
    size: tuple[int, int],
    rng: np.random.Generator,
    max_tries: int = 250,
) -> Image.Image | None:
    rgb = image.convert("RGB")
    crop_w = max(1, min(size[0], rgb.width))
    crop_h = max(1, min(size[1], rgb.height))
    forbidden = np.asarray(polygon_mask(rgb.size, forbidden_polygons), dtype=np.uint8)
    if rgb.width < crop_w or rgb.height < crop_h:
        return None
    for _ in range(max_tries):
        left = int(rng.integers(0, rgb.width - crop_w + 1))
        top = int(rng.integers(0, rgb.height - crop_h + 1))
        window = forbidden[top : top + crop_h, left : left + crop_w]
        if not np.any(window):
            return rgb.crop((left, top, left + crop_w, top + crop_h))
    return None


def save_image(path: Path, image: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=95)
