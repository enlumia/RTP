"""Fixed-evidence crop-injection utilities used by the interference studies."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable

from PIL import Image


CONTROLS = ("real", "blank", "patch_shuffled", "layout_matched")


def clamp_box(box: Iterable[float], width: int, height: int) -> list[int]:
    x0, y0, x1, y1 = (int(round(float(value))) for value in box)
    x0, y0 = max(0, min(width, x0)), max(0, min(height, y0))
    x1, y1 = max(0, min(width, x1)), max(0, min(height, y1))
    if x1 <= x0:
        x1 = min(width, x0 + 1)
    if y1 <= y0:
        y1 = min(height, y0 + 1)
    return [x0, y0, x1, y1]


def xywh_to_xyxy(box: Iterable[float], width: int, height: int) -> list[int]:
    x, y, w, h = (float(value) for value in box)
    return clamp_box([x, y, x + w, y + h], width, height)


def square_around(box: Iterable[float], width: int, height: int, side: int) -> list[int]:
    side = min(int(side), width, height)
    x0, y0, x1, y1 = (float(value) for value in box)
    left = max(0, min(width - side, int(round((x0 + x1 - side) / 2.0))))
    top = max(0, min(height - side, int(round((y0 + y1 - side) / 2.0))))
    return [left, top, left + side, top + side]


def intersects(left: Iterable[float], right: Iterable[float]) -> bool:
    x0, y0, x1, y1 = (float(value) for value in left)
    a0, b0, a1, b1 = (float(value) for value in right)
    return max(x0, a0) < min(x1, a1) and max(y0, b0) < min(y1, b1)


def sample_nonoverlapping_boxes(width: int, height: int, side: int, count: int, avoid: list[list[int]], rng: random.Random) -> list[list[int]]:
    boxes: list[list[int]] = []
    if side > width or side > height:
        raise ValueError("Fixed crop side exceeds image dimensions")
    for _ in range(count):
        chosen = None
        for _attempt in range(5000):
            x0 = rng.randint(0, width - side)
            y0 = rng.randint(0, height - side)
            candidate = [x0, y0, x0 + side, y0 + side]
            if not any(intersects(candidate, existing) for existing in avoid + boxes):
                chosen = candidate
                break
        if chosen is None:
            for y0 in range(0, height - side + 1):
                for x0 in range(0, width - side + 1):
                    candidate = [x0, y0, x0 + side, y0 + side]
                    if not any(intersects(candidate, existing) for existing in avoid + boxes):
                        chosen = candidate
                        break
                if chosen is not None:
                    break
        if chosen is None:
            raise RuntimeError("No non-overlapping distractor crop exists for this sample")
        boxes.append(chosen)
    return boxes


def compact_layout(boxes: list[list[int]], crops: list[Image.Image]) -> Image.Image:
    """Preserve original spatial arrangement while removing unused image spans."""
    if not boxes or len(boxes) != len(crops):
        raise ValueError("compact_layout needs one crop for every box")
    xs = sorted({value for box in boxes for value in (box[0], box[2])})
    ys = sorted({value for box in boxes for value in (box[1], box[3])})
    x_map, y_map = {}, {}
    cursor = 0
    for left, right in zip(xs[:-1], xs[1:]):
        x_map[left] = cursor
        if any(box[0] < right and box[2] > left for box in boxes):
            cursor += right - left
    x_map[xs[-1]] = cursor
    width = max(1, cursor)
    cursor = 0
    for top, bottom in zip(ys[:-1], ys[1:]):
        y_map[top] = cursor
        if any(box[1] < bottom and box[3] > top for box in boxes):
            cursor += bottom - top
    y_map[ys[-1]] = cursor
    canvas = Image.new("RGBA", (width, max(1, cursor)), (0, 0, 0, 0))
    for box, crop in zip(boxes, crops):
        if crop.size != (box[2] - box[0], box[3] - box[1]):
            raise ValueError("Crop pixels do not match their fixed spatial slot")
        canvas.alpha_composite(crop.convert("RGBA"), (x_map[box[0]], y_map[box[1]]))
    return canvas.convert("RGB")


def _patch_shuffle(crop: Image.Image, rng: random.Random, patch_side: int) -> Image.Image:
    width, height = crop.size
    if width % patch_side or height % patch_side:
        raise ValueError("Patch-shuffled controls require crop dimensions divisible by patch size")
    slots = [(x, y) for y in range(0, height, patch_side) for x in range(0, width, patch_side)]
    patches = [crop.crop((x, y, x + patch_side, y + patch_side)) for x, y in slots]
    rng.shuffle(patches)
    output = Image.new("RGB", crop.size)
    for (x, y), patch in zip(slots, patches):
        output.paste(patch, (x, y))
    return output


def controlled_crops(
    image: Image.Image,
    gt_boxes: list[list[int]],
    distractor_boxes: list[list[int]],
    control: str,
    sample_id: str,
    seed: int,
    donor: Image.Image | None = None,
    blank_rgb: tuple[int, int, int] = (127, 127, 127),
    patch_side: int = 14,
) -> list[Image.Image]:
    if control not in CONTROLS:
        raise ValueError(f"Unknown control: {control}")
    source = image.convert("RGB")
    targets = [source.crop(tuple(box)) for box in gt_boxes]
    real = [source.crop(tuple(box)) for box in distractor_boxes]
    if control == "real":
        return targets + real
    if control == "blank":
        return targets + [Image.new("RGB", crop.size, blank_rgb) for crop in real]
    if control == "patch_shuffled":
        return targets + [
            _patch_shuffle(crop, random.Random(seed + 1_000_003 * int(sample_id) + 7_919 * (index + 1)), patch_side)
            for index, crop in enumerate(real)
        ]
    if donor is None:
        raise ValueError("layout_matched requires a donor image")
    donor = donor.convert("RGB")
    donor_crops = []
    for box, target_crop in zip(distractor_boxes, real):
        x0, y0, x1, y1 = box
        donor_box = clamp_box([
            round(x0 * donor.width / source.width), round(y0 * donor.height / source.height),
            round(x1 * donor.width / source.width), round(y1 * donor.height / source.height),
        ], donor.width, donor.height)
        donor_crops.append(donor.crop(tuple(donor_box)).resize(target_crop.size, Image.Resampling.BICUBIC))
    return targets + donor_crops


def answer_prompt(question: str) -> str:
    """Return the frozen fixed-evidence intervention prompt.

    This intentionally preserves the answer instruction used by the audited
    crop-injection protocol rather than using RTP's formal LPD-only prompt.
    The intervention compares packets under an unchanged two-image answerer.
    """
    text = str(question)
    if "answer with the option" not in text.lower():
        text = text.rstrip() + "\nAnswer with the option's letter from the given choices directly."
    return (
        "The first image is the original image. The second image is a localized patch display "
        "composed of cropped regions from the original image. Use both images to answer.\n"
        + text
    )
