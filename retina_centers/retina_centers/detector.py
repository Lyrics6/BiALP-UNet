from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .structure import optic_disc_candidates
from .arcades import estimate_arcades
from .fovea import locate_fovea
from .position_prior import load_position_model,MODEL_PATH
from .postprocess import postprocess_fovea

import cv2
import numpy as np

METHOD_VERSION = "v5"
METHOD_NAME = "Development-calibrated and locally refined retinal centers v5"


@dataclass
class DetectionResult:
    od_center: tuple[float, float]
    fovea_center: tuple[float, float]
    od_radius: float
    fov_diameter: float
    od_score: float
    fovea_score: float
    review_reasons: list[str]
    image_size: tuple[int, int]

    def to_dict(self) -> dict:
        return asdict(self)


def read_image(path: str | Path) -> np.ndarray:
    """Unicode-safe Windows image loading, returned in OpenCV BGR order."""
    path = Path(path)
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def write_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    encoded.tofile(path)


def blur(array: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(array, (0, 0), max(.5, sigma))


def normalized(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
    low, high = np.percentile(array[mask], [2, 98])
    return np.clip((array - low) / max(float(high - low), 1e-6), 0, 1).astype(np.float32)


def field_mask(image: np.ndarray) -> np.ndarray:
    strength = image.max(axis=2)
    threshold = max(8, float(np.percentile(strength, 95)) * .08)
    mask = (strength > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        raise ValueError("No retinal field found")
    component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = (labels == component).astype(np.uint8)
    # Fill interior holes, preserving the outside boundary.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
    if mask.sum() < image.shape[0] * image.shape[1] * .1:
        raise ValueError("Retinal field is too small")
    return mask.astype(bool)


class CenterDetector:
    """Deterministic detector with a bundled development-fitted position model.

    Inference receives images only; no annotations or image identifiers enter it.

    Input is a uint8 HxWx3 BGR image. Results use zero-based x,y coordinates
    on the input image, even when the internal working image is resized.
    Scores are heuristic response scores, NOT calibrated probabilities.
    """

    def __init__(self, max_dimension: int = 768, *, fovea_method: str | None = None):
        if max_dimension < 256:
            raise ValueError("max_dimension must be at least 256")
        self.position_model=None
        if fovea_method is None:
            self.position_model=load_position_model() if MODEL_PATH.exists() else None
            fovea_method=self.position_model.get('selected_method','baseline') if self.position_model else 'baseline'
        if fovea_method not in {"baseline", "arcade", "learned", "refine", "combined"}:
            raise ValueError("Unknown fovea_method")
        if fovea_method in {'learned','refine','combined'} and self.position_model is None:
            self.position_model=load_position_model()
        self.max_dimension = max_dimension
        self.fovea_method = fovea_method

    def detect(self, image: np.ndarray, *, return_debug: bool = False):
        if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
                or image.dtype != np.uint8 or min(image.shape[:2]) < 64):
            raise ValueError("Expected a uint8 BGR image HxWx3, at least 64x64")
        height, width = image.shape[:2]
        factor = min(1., self.max_dimension / max(height, width))
        small = cv2.resize(image, (round(width * factor), round(height * factor)), interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        sx, sy = width / w, height / h
        mask = field_mask(small)
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        ys, xs = np.nonzero(mask)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        radius = min(xs.max() - xs.min(), ys.max() - ys.min()) / 2
        if radius < 25:
            raise ValueError("Retinal field is too small to localize")
        green = small[:, :, 1].astype(np.float32) / 255
        red = small[:, :, 2].astype(np.float32) / 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
        vessels = np.maximum(closed - green, 0)
        vessel_density = normalized(blur(vessels, radius * .07), mask)
        smooth = blur(.8 * closed + .2 * red, radius * .035)
        contrast = smooth - blur(smooth, radius * .22)
        interior = mask & (distance > radius * .12)
        yy, xx = np.mgrid[:h, :w]
        disc_prior = np.exp(-.5 * (((np.abs(xx - cx) / radius - .78) / .30)**2
                                  + ((yy - cy) / (radius * .45))**2))
        raw_od_map = (.45 * normalized(contrast, interior)
                  + .20 * normalized(smooth, interior) + .20 * vessel_density + .15 * disc_prior)
        od_map = raw_od_map.copy()
        disc_search = interior & (np.abs(xx - cx) > radius * .38) & (np.abs(yy - cy) < radius * .65)
        od_map[~disc_search] = -1
        candidates, thick_field = optic_disc_candidates(
            smooth, closed, green, vessels, od_map, disc_search, radius,
            score_map=raw_od_map, field_mask=interior, vessel_mask=mask, return_vessels=True)
        selected = candidates[0]
        ox, oy, od_radius = selected['x'], selected['y'], selected['radius']
        od_score = selected['score']
        # Two independent localizations can agree on the same disc while having
        # different boundary/cup biases. Average only within a local agreement gate.
        peak_y, peak_x = np.unravel_index(np.argmax(od_map), od_map.shape)
        peak_d2 = (xx-peak_x)**2+(yy-peak_y)**2
        peak_local = peak_d2 < (radius*.16)**2
        peak_ring = (peak_d2 < (radius*.23)**2) & ~peak_local & mask
        background = float(np.median(smooth[peak_ring]))
        cutoff = background + .40*(float(smooth[peak_y, peak_x])-background)
        _, peak_labels = cv2.connectedComponents(np.uint8(peak_local & (smooth > cutoff)))
        label = peak_labels[peak_y, peak_x]
        if label:
            ay, ax = np.nonzero(peak_labels == label)
            anchor_x, anchor_y = float(ax.mean()), float(ay.mean())
            if np.hypot(ox-anchor_x, oy-anchor_y) < radius*.25:
                ox, oy = (ox+anchor_x)/2, (oy+anchor_y)/2
        side = 1 if ox < cx else -1
        arcade = (estimate_arcades(thick_field['strength'], (ox,oy), radius, side)
                  if self.fovea_method == 'arcade' else None)
        fovea = locate_fovea(closed, vessel_density, interior, (ox,oy), radius, side,
                             arcade=arcade, blend=.35, strategy='rotate')
        fx, fy, fovea_score = fovea['x'], fovea['y'], fovea['score']
        arcade_debug = dict(arcade or {}, method=self.fovea_method,
                            applied=bool(fovea['arcade_weight'] > 0),
                            angle_used_degrees=fovea['angle_used_degrees'],
                            blend_weight=fovea['arcade_weight'],
                            od_center=[float(ox),float(oy)],radius=float(radius),side=side,
                            expected_point=fovea['expected_point'])
        review = []
        if selected['appearance_score'] < .45:
            review.append("weak_optic_disc_response")
        review.extend(fovea['review_reasons'])
        if np.std(green[mask]) < .045:
            review.append("low_contrast")
        if len(candidates) > 1 and candidates[0]['score']-candidates[1]['score'] < .045:
            review.append("ambiguous_optic_disc_candidates")
        if selected['shape'] < .25:
            review.append("weak_optic_disc_shape")
        if self.fovea_method == 'arcade' and not arcade_debug['applied']:
            review.append("arcade_geometry_fallback")
        if not selected['vessel_evidence_used'] or selected['thick_region_support'] < .08:
            review.append("weak_thick_vessel_support")
        original_od=((ox+.5)*sx-.5,(oy+.5)*sy-.5)
        coarse_fovea=((float(fx)+.5)*sx-.5,(float(fy)+.5)*sy-.5)
        final_fovea,position_debug,fine_debug=postprocess_fovea(
            image,original_od,coarse_fovea,radius*(sx+sy)/2,side,self.fovea_method,self.position_model)
        result = DetectionResult(
            original_od,tuple(final_fovea),
            od_radius * (sx + sy) / 2, radius * (sx + sy),
            od_score, fovea_score, review, (width, height))
        if return_debug:
            return result, {"image": small, "field_mask": mask, "od_response": od_map,
                            "fovea_response": fovea["response"], "fovea_prior": fovea["prior"],
                            "arcade_fit": arcade_debug, "vessel_response": vessel_density,
                            "position_adjustment": position_debug,"fine_localization": fine_debug,
                            "thick_vessel_response": thick_field['strength'],
                            "thick_vessel_tangent_x": thick_field['tangent_x'],
                            "thick_vessel_tangent_y": thick_field['tangent_y'],
                            "bright_region_response": fovea["bright_regions"], "od_candidates": candidates}
        return result


def detect_centers(image: np.ndarray) -> DetectionResult:
    return CenterDetector().detect(image)
