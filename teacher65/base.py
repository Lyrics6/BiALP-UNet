"""Capture existing 5.6/6.5 intermediate arrays without changing inference."""
from pathlib import Path
import sys,time,os,json,gc,zipfile,hashlib
R=Path(__file__).resolve().parent
os.chdir(R.parent)
sys.path.insert(0,str(R.parent/'stage5/stable56'))
import run_image as f
from PIL import Image
import numpy as np,cv2
cv2.setNumThreads(2)
f.torch.set_num_threads(3)
keep=f.raw_fov45
def field(a,shape):
    result=keep(a,shape)
    Image.fromarray(result).save(out/'field.png')
    return result
f.raw_fov45=field
original=f.fb.encode
def record(a,c,z,shape):
    global recorded
    if not recorded:
        recorded=True
        for name in ['normalized','filled','vessel_mask','repair_mask','hemorrhage_protection_mask','fov']:
            arr=a[name]
            Image.fromarray(arr.astype('uint8')*255 if arr.ndim==2 else arr).save(out/(name+'.png'))
        rgb=Image.open(src).convert('RGB')
        from pipeline import preprocess
        preprocess.warp(rgb,a['matrix'],(1024,762)).save(out/'aligned.png')
        (out/'basic.json').write_text(json.dumps(dict(matrix=a['matrix'].tolist(),centers=a['centers'].tolist(),warning=a['center_review_reasons'],version=a['basic_version'],outside_change=int(a['outside_repair_max_abs_change']))),'utf8')
        for k in ['background','global_rgb','local']:
            Image.fromarray(np.clip(z[k],0,255).astype('uint8')).save(out/(k+'.png'))
        s=f.fb.sg.bridge.score_output(z,a['fov'],*f.fb.sg.bridge.settings())['detail']
        h=cv2.applyColorMap(np.uint8(np.clip(s*127.5,0,255)),cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
        h[~a['fov']]=0
        Image.fromarray(h).save(out/'response.png')
    return original(a,c,z,shape)
f.fb.encode=record
keys=[t['nearest_id'] for t in json.loads(Path('extension_restart_20261211/data_sources/segmentation_verified_content_matches.json').read_text('utf-8-sig'))]+['IDRiD_081']
paths=[Path('retina_centers/data/idrid/images')/(k+'.jpg') for k in keys]
if len(sys.argv)>1:
    if sys.argv[1]=='extra':paths=sorted((R/'extra').glob('*.*'))
    else:paths=paths[int(sys.argv[1])::int(sys.argv[2])]
for src in paths:
    src=src.resolve()
    out=R/'up'/src.stem
    if (out/'ready').exists():continue
    start=time.monotonic()
    print(src,'start')
    out.mkdir(parents=True,exist_ok=True)
    recorded=False
    f.run(src,out/'base56','cuda')
    assert recorded and (out/'field.png').exists()
    (out/'ready').write_text(str(src),'utf8')
    print('done',src.stem,time.monotonic()-start)
    gc.collect()
    f.torch.cuda.empty_cache()
