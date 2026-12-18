"""Automatic optic-disc and fovea localization. Coordinates are original-image x,y."""
from .detector import CenterDetector, DetectionResult
from .triple import TripleCenterDetector

def detect_centers(image):
    """Current default: both centers from the neural ensemble (optional torch)."""
    from .neural_centers import NeuralCenterDetector
    return NeuralCenterDetector().detect(image)


def __getattr__(name):
    if name=='NeuralCenterDetector':
        from .neural_centers import NeuralCenterDetector
        return NeuralCenterDetector
    raise AttributeError(name)


__all__ = ["CenterDetector", "DetectionResult", "detect_centers", "TripleCenterDetector", "NeuralCenterDetector"]
