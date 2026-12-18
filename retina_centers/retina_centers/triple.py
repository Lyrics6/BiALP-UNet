"""Optional priority 1+2+3 experiment, preserving the v5 default detector."""
from dataclasses import replace

from .detector import CenterDetector
from .position_prior import MODEL_PATH,load_position_model
from .postprocess import postprocess_fovea

TRIPLE_MODEL_PATH=MODEL_PATH.with_name('fovea_position_123.json')


class TripleCenterDetector:
    """Apply arcade coarse localization, position calibration, then fine search.

    The bundled experimental configuration is chosen on development OOF scores.
    It does not change the default 2+3 detector or its fitted model.
    """
    fovea_method='triple'

    def __init__(self,max_dimension=768):
        self.coarse_detector=CenterDetector(max_dimension,fovea_method='arcade')
        self.position_model=load_position_model(TRIPLE_MODEL_PATH)

    def detect(self,image,*,return_debug=False):
        coarse,debug=self.coarse_detector.detect(image,return_debug=True)
        point,metadata,fine=postprocess_fovea(
            image,coarse.od_center,coarse.fovea_center,coarse.fov_diameter/2,
            debug['arcade_fit']['side'],'combined',self.position_model)
        metadata.update(method='triple',triple_variant=self.position_model['triple_variant'])
        result=replace(coarse,fovea_center=tuple(point))
        debug.update(position_adjustment=metadata,fine_localization=fine)
        debug['arcade_fit']['method']='triple'
        return (result,debug) if return_debug else result
