"""Image-only shape and vessel evidence for anatomical landmark candidates."""
from __future__ import annotations

import cv2
import numpy as np

from .thick_vessels import thick_vessel_field, convergence_evidence


def gaussian(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), max(.5, sigma))


def sample(image, x, y):
    return cv2.remap(image, np.asarray(x, np.float32), np.asarray(y, np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def vessel_directions(green, vessels):
    image = gaussian(green, 1)
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (gaussian(v, 2.0) for v in [gx*gx, gy*gy, gx*gy])
    theta = .5 * np.arctan2(2*jxy, jxx-jyy) + np.pi/2
    coherence = np.sqrt((jxx-jyy)**2 + 4*jxy*jxy) / (jxx+jyy+1e-7)
    return np.cos(theta), np.sin(theta), coherence * vessels


def optic_disc_candidates(smooth, closed, green, vessels, response, search, radius,
                          *, score_map=None, field_mask=None, vessel_mask=None, return_vessels=False):
    """Rank multiple bright regions by size, roundness, edges and convergence.

    Roundness is soft evidence: an elliptical disc can remain a valid candidate.
    Lesion color alone cannot distinguish a bright lesion from an optic disc.
    """
    h, w = smooth.shape
    score_map = response if score_map is None else score_map
    field_mask = search if field_mask is None else field_mask
    vessel_mask = field_mask if vessel_mask is None else vessel_mask
    yy, xx = np.mgrid[:h, :w]
    pending = response.copy()
    peaks = []
    for _ in range(14):
        y, x = np.unravel_index(np.argmax(pending), pending.shape)
        if pending[y, x] < 0:
            break
        peaks.append((x, y))
        pending[(xx-x)**2+(yy-y)**2 < (radius*.16)**2] = -1
    tx, ty, vessel_weight = vessel_directions(green, vessels)
    # The ridge extractor already removes its own field-edge margin. Reusing the
    # eroded center-search mask would discard peripheral vessel roots twice.
    thick_field = thick_vessel_field(green, vessel_mask, radius)
    angle = np.linspace(0, 2*np.pi, 48, endpoint=False).reshape(1, -1)
    candidates = []
    for px, py in peaks:
        # A local segmentation at several levels accommodates exposure changes.
        reach = round(radius*.43)
        left, right = max(0, px-reach), min(w, px+reach+1)
        top, bottom = max(0, py-reach), min(h, py+reach+1)
        crop = smooth[top:bottom, left:right]
        dy, dx = np.mgrid[top:bottom, left:right]
        d2 = (dx-px)**2 + (dy-py)**2
        ring = (d2 > (radius*.17)**2) & (d2 < (radius*.25)**2)
        background = float(np.median(crop[ring])) if ring.any() else float(np.median(crop))
        peak = float(smooth[py, px])
        shapes = []
        for level in [.30, .45, .60]:
            threshold = background + level*(peak-background)
            binary = (crop > threshold).astype(np.uint8)
            count, labels, _, _ = cv2.connectedComponentsWithStats(binary)
            label = labels[py-top, px-left]
            if label == 0:
                continue
            component = np.uint8(labels == label)
            # Do not mistake an artificially cropped region for a circular one.
            if np.any(component[0]) or np.any(component[-1]) or np.any(component[:,0]) or np.any(component[:,-1]):
                continue
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(contour)
            if area < np.pi*(radius*.045)**2 or area > np.pi*(radius*.23)**2:
                continue
            perimeter = cv2.arcLength(contour, True)
            circularity = min(1., 4*np.pi*area/max(perimeter**2, 1))
            m = cv2.moments(contour)
            x, y = left+m['m10']/m['m00'], top+m['m01']/m['m00']
            # Proposal exclusions must not invalidate a refined center that is
            # still inside the retinal field (e.g. a disc near the proposal band).
            if not field_mask[round(y), round(x)]:
                continue
            axis_ratio = 1.
            if len(contour) >= 5:
                _, axes, _ = cv2.fitEllipse(contour)
                axis_ratio = min(axes)/max(max(axes), 1e-6)
            solidity = area / max(cv2.contourArea(cv2.convexHull(contour)), 1)
            r = np.sqrt(area/np.pi)
            size_prior = np.exp(-.5*(np.log(r/(radius*.10))/.55)**2)
            shape = circularity * np.sqrt(axis_ratio) * solidity * size_prior
            shapes.append((float(x), float(y), float(r), float(shape)))
        # Include the unsegmented peak as a fallback, with weaker shape evidence.
        local = d2 < (radius*.16)**2
        fallback = np.uint8(local & (crop > background + .40*(peak-background)))
        _, fallback_labels = cv2.connectedComponents(fallback)
        fallback_label = fallback_labels[py-top, px-left]
        if fallback_label:
            fy, fx = np.nonzero(fallback_labels == fallback_label)
            shapes.append((float(fx.mean()+left), float(fy.mean()+top), radius*.10, .15))
        else:
            shapes.append((float(px), float(py), radius*.10, .15))
        for x, y, r, shape in shapes:
            margin = round(radius*.51)
            x0, x1 = max(0, round(x)-margin), min(w, round(x)+margin+1)
            y0, y1 = max(0, round(y)-margin), min(h, round(y)+margin+1)
            dy, dx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            d2 = (dx-x)**2 + (dy-y)**2
            annulus = (d2 > (radius*.13)**2) & (d2 < (radius*.50)**2)
            weights = vessel_weight[y0:y1, x0:x1] * annulus
            alignment = ((dx-x)*tx[y0:y1, x0:x1] + (dy-y)*ty[y0:y1, x0:x1])**2 / np.maximum(d2, 1)
            convergence = float(np.sum(weights*(2*alignment-1)) / max(weights.sum(), 1e-6))
            convergence = max(0., convergence)
            inner = sample(closed, x + .70*r*np.cos(angle), y + .70*r*np.sin(angle))
            outer = sample(closed, x + 1.30*r*np.cos(angle), y + 1.30*r*np.sin(angle))
            radial_difference = (inner-outer).ravel()
            # A real disc tends to have a surrounding intensity drop over many angles.
            edge = float(np.clip(np.median(radial_difference)/.15, 0, 1))
            edge *= float(np.mean(radial_difference > .015))
            brightness = float(score_map[round(y), round(x)])
            score = .35*brightness + .25*shape + .25*convergence + .15*edge
            candidates.append(dict(x=x, y=y, radius=float(r), score=float(score),
                                   shape=shape, convergence=convergence, edge=edge,
                                   brightness=brightness, appearance_score=float(score),
                                   **convergence_evidence(thick_field,x,y,radius)))
    # Vessel roots may lie within the disc away from its geometric center. Pool
    # evidence over one disc-sized neighborhood, while retaining the shape center.
    for c in candidates:
        nearby = [p for p in candidates if np.hypot(p['x']-c['x'],p['y']-c['y']) < radius*.22]
        c['thick_region_support'] = max(p['thick_convergence'] for p in nearby)
    usable_vessels = bool(candidates) and max(c['thick_region_support'] for c in candidates) >= .08
    for c in candidates:
        c['vessel_evidence_used'] = usable_vessels
        if usable_vessels:
            c['score'] = .65*c['appearance_score'] + .35*c['thick_region_support']
    candidates.sort(key=lambda c:c['score'], reverse=True)
    unique = []
    for c in candidates:
        if all((c['x']-p['x'])**2+(c['y']-p['y'])**2 > (radius*.055)**2 for p in unique):
            unique.append(c)
    if not unique:
        raise ValueError('No optic-disc candidate found')
    return (unique, thick_field) if return_vessels else unique
