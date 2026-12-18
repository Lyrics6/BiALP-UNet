"""Cache image-only v3 evidence to prototype arcades without repeating OD detection."""
from pathlib import Path
import csv
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from retina_centers.detector import CenterDetector,read_image


def main():
    cv2.setNumThreads(2)
    folder=Path('work/arcade_cache');folder.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader(Path('data/idrid/annotations.csv').open(encoding='utf-8-sig')))
    rows=[r for r in rows if r['split']=='development']
    for i,row in enumerate(rows):
        path=folder/(row['image_id']+'.npz')
        if path.exists():continue
        result,debug=CenterDetector(fovea_method='baseline').detect(read_image(Path('data/idrid')/row['image_path']),return_debug=True)
        # No annotation coordinates are written into the model-input cache.
        np.savez_compressed(path,image=debug['image'],mask=debug['field_mask'],
                            strength=debug['thick_vessel_response'],vessel_density=debug['vessel_response'],
                            result_json=json.dumps(result.to_dict()))
        if (i+1)%20==0:print('cached',i+1,'/',len(rows),flush=True)
    print('cached development images',len(rows),flush=True)


if __name__=='__main__':main()
