"""Frozen coursework submission. Input uint8 BGR, output original-image float x,y."""
from .submission_centers import SubmissionCenterDetector
from .detector import DetectionResult
CenterDetector = SubmissionCenterDetector
_detector = None
def detect_centers(image):
    global _detector
    if _detector is None: _detector = SubmissionCenterDetector()
    return _detector.detect(image)
__all__ = ['SubmissionCenterDetector','CenterDetector','DetectionResult','detect_centers']
