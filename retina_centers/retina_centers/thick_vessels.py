"""Dark-ridge evidence with paired flanks, for optic-disc candidate ranking."""
from __future__ import annotations

import cv2
import numpy as np


def thick_vessel_field(green: np.ndarray, mask: np.ndarray, radius: float) -> dict:
    """Extract elongated dark lines rather than arbitrary bright-region edges.

    A ridge must be darker than BOTH transverse flanks. This rejects a simple
    brightness step, which can otherwise have a strong structure-tensor response.
    Scales are in working-image pixels, relative to the estimated retinal radius.
    """
    green = np.asarray(green, dtype=np.float32)
    radius = float(radius)
    h, w = green.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    best = np.zeros_like(green)
    tangent_x, tangent_y = np.zeros_like(green), np.zeros_like(green)
    scales = np.zeros_like(green)
    for relative_sigma in [.006, .009, .0135]:
        sigma = max(.8, radius*relative_sigma)
        smoothed = cv2.GaussianBlur(green, (0,0), sigma)
        hxx = cv2.Sobel(smoothed, cv2.CV_32F, 2, 0, ksize=3)
        hyy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 2, ksize=3)
        hxy = cv2.Sobel(smoothed, cv2.CV_32F, 1, 1, ksize=3)
        discriminant = np.sqrt((hxx-hyy)**2 + 4*hxy*hxy)
        larger = (hxx+hyy+discriminant)/2
        smaller = (hxx+hyy-discriminant)/2
        theta = .5*np.arctan2(2*hxy, hxx-hyy)
        nx, ny = np.cos(theta), np.sin(theta)
        offset = 2.2*sigma
        plus = cv2.remap(smoothed, xx+offset*nx, yy+offset*ny, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
        minus = cv2.remap(smoothed, xx-offset*nx, yy-offset*ny, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)
        paired_contrast = np.maximum(np.minimum(plus-smoothed, minus-smoothed), 0)
        ratio = np.abs(smaller)/np.maximum(larger, 1e-7)
        line_shape = np.exp(-.5*(ratio/.45)**2)
        response = paired_contrast*line_shape*(larger > 0)*np.sqrt(sigma)
        update = response > best
        best[update] = response[update]
        tangent_x[update], tangent_y[update] = -ny[update], nx[update]
        scales[update] = sigma
    best[~mask] = 0
    distance = cv2.distanceTransform(np.uint8(mask), cv2.DIST_L2, 5)
    best[distance < radius*.08] = 0
    high = float(np.percentile(best[mask], 98))
    binary = np.uint8(best > max(.003, high*.22))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    keep = np.zeros(count, bool)
    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]
        extent = max(stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT])
        keep[label] = area >= radius*.08 and extent >= radius*.12
    support = keep[labels]
    strength = np.clip(best/max(high, .015), 0, 1)*support
    return dict(strength=strength.astype(np.float32), tangent_x=tangent_x,
                tangent_y=tangent_y, scale=scales, mask=support)


def convergence_evidence(field: dict, x: float, y: float, radius: float) -> dict:
    strength = field['strength']
    h, w = strength.shape
    reach = round(radius*.64)
    x0, x1 = max(0, round(x)-reach), min(w, round(x)+reach+1)
    y0, y1 = max(0, round(y)-reach), min(h, round(y)+reach+1)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx-x, yy-y
    dist2 = dx*dx+dy*dy
    dist = np.sqrt(dist2)
    annulus = (dist > radius*.12) & (dist < radius*.62)
    tx, ty = field['tangent_x'][y0:y1,x0:x1], field['tangent_y'][y0:y1,x0:x1]
    weights = strength[y0:y1,x0:x1]*annulus
    perpendicular = np.abs(dx*ty-dy*tx)
    alignment = np.exp(-.5*(perpendicular/(radius*.035 + dist*.12))**2)
    aligned = weights*alignment
    total, aligned_mass = float(weights.sum()), float(aligned.sum())
    radial_agreement = aligned_mass/max(total, 1e-6)
    cos2, sin2 = tx*tx-ty*ty, 2*tx*ty
    concentration = np.hypot(np.sum(aligned*cos2),np.sum(aligned*sin2))/max(aligned_mass,1e-6)
    diversity = float(np.clip(1-concentration, 0, 1))
    angle = np.mod(np.arctan2(dy,dx), 2*np.pi)
    sectors = np.minimum((angle*12/(2*np.pi)).astype(int),11)
    masses = np.bincount(sectors.ravel(), weights=aligned.ravel(), minlength=12)
    p = masses/max(masses.sum(),1e-6)
    effective_sectors = float(np.exp(-np.sum(p*np.log(p+1e-9))))
    density = aligned_mass/max(np.pi*(radius*.62)**2, 1)
    density_score = float(np.clip(density/.035, 0, 1))
    fan_score = float(np.clip((effective_sectors-1)/4, 0, 1))
    score = radial_agreement*np.sqrt(diversity)*np.sqrt(density_score)*fan_score
    return dict(thick_convergence=float(score), thick_radial_agreement=radial_agreement,
                thick_direction_diversity=diversity, thick_density=density,
                thick_effective_sectors=effective_sectors)
