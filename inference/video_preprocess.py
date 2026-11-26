"""Shared, stateless image tiling and normalization for streaming inference."""

import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(ar, target_ratios, w, h, image_size):
    best_diff, best = float("inf"), (1, 1)
    area = w * h
    for ratio in target_ratios:
        target = ratio[0] / ratio[1]
        diff = abs(ar - target)
        if diff < best_diff:
            best_diff, best = diff, ratio
        elif diff == best_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best = ratio
    return best


def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False):
    w, h = image.size
    ar = w / h
    target_ratios = sorted(
        set(
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        ),
        key=lambda x: x[0] * x[1],
    )
    target_ratio = find_closest_aspect_ratio(ar, target_ratios, w, h, image_size)
    target_w, target_h = image_size * target_ratio[0], image_size * target_ratio[1]
    blocks = target_ratio[0] * target_ratio[1]
    resized = image.resize((target_w, target_h))
    out = []
    for i in range(blocks):
        columns = target_w // image_size
        box = (
            (i % columns) * image_size,
            (i // columns) * image_size,
            ((i % columns) + 1) * image_size,
            ((i // columns) + 1) * image_size,
        )
        out.append(resized.crop(box))
    if use_thumbnail and len(out) != 1:
        out.append(image.resize((image_size, image_size)))
    return out


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "build_transform",
    "dynamic_preprocess",
    "find_closest_aspect_ratio",
]
