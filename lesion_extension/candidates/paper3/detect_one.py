"""Query interface for a NEW filled RGB in the existing 1024x762 frozen canvas."""
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from threadpoolctl import threadpool_limits
from model import SharedNoiseLRMF

R=Path(__file__).resolve().parent

def detect(filled_rgb,valid_mask,model_path=None,layout_path=None):
    model=SharedNoiseLRMF.load(model_path or R/'results/main/model.npz')
    layout=np.load(layout_path or R/'data/matrix.npz',allow_pickle=False)
    meta=json.loads((R/'data/manifest.json').read_text(encoding='utf8'))
    reference=R/'data/reference_mask.png'
    rgb=np.asarray(filled_rgb);mask=np.asarray(valid_mask)>0
    if rgb.dtype!=np.uint8 or rgb.shape!=tuple(reversed(meta['canvas_wh']))+(3,) or mask.shape!=rgb.shape[:2]:
        raise ValueError('Expected RGB uint8 and valid mask in frozen 1024x762 canvas; run alignment/color/vessel fill first')
    box=tuple(layout['roi']);shape=tuple(layout['shape']);wh=tuple(reversed(shape))
    im=Image.fromarray(rgb).crop(box).resize(wh,Image.Resampling.BILINEAR)
    m=np.array(Image.fromarray(mask.astype('uint8')*255).crop(box).resize(wh,Image.Resampling.NEAREST))>0
    # Reference ROI boundary is included in the packaged layout mask.
    rm=np.array(Image.open(reference).crop(box).resize(wh,Image.Resampling.NEAREST))>0
    m=binary_erosion(m & rm,iterations=2)
    active=layout['active'];m=m.ravel(order='F')[active,None]
    x=(np.array(im)[:,:,1]/255.).ravel(order='F')[active,None]
    maps,v=model.query(x,m)
    result={}
    for key,values in maps.items():
        arr=np.zeros(active.size);arr[active]=values[:,0];result[key]=arr.reshape(shape,order='F').astype('float32')
    validity=np.zeros(active.size,bool);validity[active]=m[:,0]
    result['valid_mask']=validity.reshape(shape,order='F')
    result['roi_in_canvas']=box
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--filled',required=True);p.add_argument('--mask',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    result=detect(np.array(Image.open(args.filled).convert('RGB')),np.array(Image.open(args.mask)))
    np.savez_compressed(out/'detection.npz',**result)
    for name in ['background','residual','lesion']:
        Image.fromarray(np.uint8(np.clip(result[name],0,1)*255)).save(out/(name+'.png'))
    Image.fromarray(result['valid_mask'].astype('uint8')*255).save(out/'valid_mask.png')
    print(out,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
