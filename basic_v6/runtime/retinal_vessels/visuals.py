"""Human-readable output panels; ground truth is used only for evaluation panels."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .io_utils import save_image, write_json


def _panel(images: list[np.ndarray], titles: list[str], width: int = 480) -> Image.Image:
    thumbs = []
    for array in images:
        array = array.astype(np.uint8) * 255 if array.dtype == bool else array
        im = Image.fromarray(array).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)))
        thumbs.append(im)
    height = max(im.height for im in thumbs)
    panel = Image.new("RGB", (width * len(images), height + 42), "white")
    draw = ImageDraw.Draw(panel)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default(size=16)
    for i, (im, title) in enumerate(zip(thumbs, titles)):
        panel.paste(im, (width * i, 42))
        draw.text((width * i + 10, 10), title, fill="black", font=font)
    return panel


def error_rgb(truth: np.ndarray, mask: np.ndarray, fov: np.ndarray) -> np.ndarray:
    result = np.zeros((*truth.shape, 3), np.uint8)
    result[truth & mask & fov] = (235, 235, 235)
    result[~truth & mask & fov] = (255, 65, 65)
    result[truth & ~mask & fov] = (65, 150, 255)
    return result


def save_outputs(output: str | Path, image_id: str, rgb: np.ndarray, result: dict,
                 repair: dict, truth: np.ndarray | None = None, metrics: dict | None = None):
    folder = Path(output) / image_id
    folder.mkdir(parents=True, exist_ok=True)
    mask = result["vessel_mask"]
    overlay = rgb.copy()
    overlay[mask] = (0.50 * rgb[mask] + 0.50 * np.array([0, 255, 80])).astype(np.uint8)
    save_image(folder / "original.png", rgb)
    save_image(folder / "fov_mask.png", result["fov_mask"])
    save_image(folder / "vessel_mask.png", mask)
    save_image(folder / "baseline_mask.png", result["baseline_mask"])
    save_image(folder / "repair_mask.png", repair["repair_mask"])
    save_image(folder / "filled.png", repair["filled_rgb"])
    save_image(folder / "overlay.png", overlay)
    # 16-bit PNG retains the response much better than an 8-bit heat map.
    save_image(folder / "vessel_score_u16.png", np.round(result["score"] * 65535).astype(np.uint16))
    images = [rgb, mask, repair["filled_rgb"]]
    titles = ["Original RGB", "Predicted vessel mask", "Vessel-filled RGB"]
    if truth is not None:
        err = error_rgb(truth, mask, result["fov_mask"])
        save_image(folder / "ground_truth.png", truth)
        save_image(folder / "errors.png", err)
        images = [rgb, truth, mask, err, repair["filled_rgb"]]
        titles = ["Original RGB", "Ground truth (evaluation)", "Prediction", "White=TP Red=FP Blue=FN", "Vessel-filled RGB"]
    _panel(images, titles).save(folder / "comparison.jpg", quality=92)
    h, w = mask.shape
    # Two fixed anatomical-independent crops avoid selecting only favorable local patches.
    bounds = [(w // 4, h // 4, 3 * w // 4, 3 * h // 4),
              (w // 8, h // 8, 5 * w // 8, 5 * h // 8)]
    for i, (x0, y0, x1, y1) in enumerate(bounds, 1):
        crop = lambda a: a[y0:y1, x0:x1]
        _panel([crop(rgb), crop(overlay), crop(repair["filled_rgb"])],
               ["Original crop", "Prediction overlay", "Filled crop"], 480).save(folder / f"closeup_{i}.jpg", quality=94)
    metadata = {k: result[k] for k in ["threshold", "method", "working_shape"]}
    metadata.update({k: repair[k] for k in ["changed_fraction_in_fov", "outside_repair_max_abs_change"]})
    if metrics:
        metadata["segmentation_metrics"] = metrics
    write_json(folder / "metadata.json", metadata)

