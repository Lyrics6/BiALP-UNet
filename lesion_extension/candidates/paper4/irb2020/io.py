from pathlib import Path
import json
import numpy as np
from PIL import Image

def load_cases(root,mask_root=None):
    root=Path(root)
    nested=sorted(root.glob('*/input.png'))
    if nested:
        paths=[(p.parent.name,p,p.parent/'fov.png') for p in nested]
    else:
        if mask_root is None:raise ValueError('Flat image folder requires --masks; alternatively use case/input.png and case/fov.png')
        masks={p.stem:p for p in Path(mask_root).iterdir() if p.is_file()}
        paths=[(p.stem,p,masks.get(p.stem)) for p in sorted(root.iterdir()) if p.suffix.lower() in ['.png','.tif','.tiff','.jpg','.jpeg']]
    if not paths:raise ValueError(f'No input images: {root}')
    result=[]
    for key,p,m in paths:
        if m is None or not m.exists():raise ValueError(f'FOV mask missing for {p}')
        im=Image.open(p);im=im.convert('RGB') if im.mode!='L' else im
        result.append(dict(key=key,image=np.asarray(im),mask=np.asarray(Image.open(m).convert('L'))>0,path=p))
    return result

def save_result(result,destination):
    d=Path(destination);d.mkdir(parents=True,exist_ok=True)
    for key in ['score','stage1_score','single_sc_score']:
        np.save(d/(key+'.npy'),result[key])
    Image.fromarray(np.uint8(np.clip(np.round(result['background']),0,255))).save(d/'background.png')
    Image.fromarray(result['modified_learning_image']).save(d/'learning_after_suppression.png')
    for key in ['analysis_mask','anomaly_mask']:
        if key in result:Image.fromarray(result[key].astype(np.uint8)*255).save(d/(key+'.png'))
    info=dict(result['metadata']);info['binary_threshold']=result.get('threshold')
    (d/'diagnostics.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
