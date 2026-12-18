"""Re-extract image features and masks from source. Freeze stage-three evidence."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
H0=HERE.parent
sys.path.insert(0,str(H0))
from data import *
import data
from types import FunctionType
from concurrent.futures import ThreadPoolExecutor
A=H/'ablation'
def scaled(fn,**globals_):
    return FunctionType(fn.__code__,dict(fn.__globals__,**globals_),fn.__name__)
def grid(side):
    resize=scaled(data.resize_info,SIDE=side)
    return scaled(data.features,SIDE=side,resize_info=resize)
def resize_guidance(v,shape,info,side):
    if side==960:return v
    w,h,x,y=info
    u,t,l,b=resize_info(np.empty(shape[:2],np.uint8))
    out=np.full((side,side,7),128,np.uint8)
    out[y:y+h,x:x+w]=cv2.resize(v[b:b+t,l:l+u],(w,h),interpolation=cv2.INTER_LINEAR)
    return out
def build(r):
    rid=r['image_id']
    p=Path(r['image_path'])
    context=A/'training'/rid/'guided.npy'
    sig=dict(code=sha(__file__),source=r['sha256'],context=sha(context))
    assert sig['context']==spec[rid]
    dirs=[HERE/'train'/str(side)/rid for side in [1536,1920]]
    if all((d/'stamp.json').exists() for d in dirs):
        for d in dirs:
            rec=get(d/'stamp.json')
            assert rec['identity']==sig and rec['archive']==sha(d/'input.npy')
        return
    assert sha(p)==r['sha256']
    with Image.open(p) as im:rgb=np.asarray(im.convert('RGB'))
    labels=[]
    for code in CODES:
        pa=r['annotations'][code]
        assert sha(pa)==r['annotation_info'][code]['sha256']
        with Image.open(pa) as im:labels.append((np.asarray(im.convert('L'))>0).astype(np.uint8))
        assert labels[-1].shape==rgb.shape[:2]
    v=np.load(context)
    for side,d in zip([1536,1920],dirs):
        x,info=grid(side)(rgb)
        w,h,l,b=info
        target=np.zeros((side,side),'uint8')
        for j,m in enumerate(labels):
            small=cv2.resize(m.astype('f'),(w,h),interpolation=cv2.INTER_AREA)
            target[b:b+h,l:l+w]|=(small>.15).astype('uint8')<<j
        target[~x.any(2)]=0
        dest=d/'input.npy'
        d.mkdir(parents=True,exist_ok=True)
        extra=resize_guidance(v,rgb.shape,info,side)
        np.save(dest,np.dstack((x,extra,target)))
        save(d/'stamp.json',dict(identity=sig,archive=sha(dest),info=info,shape=list(rgb.shape[:2])))
if __name__=='__main__':
    spec=get(A/'train_features.json')['archives']
    path=H/'fit_all.json'
    assert get(path)['source']==sha(H/'data.py')
    rows=get(path)['rows']
    start=time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(build,rows),1):
            if i==1 or i%25==0:print('Prepared',i,round(time.monotonic()-start,1))
    for side in [1536,1920]:
        lock(HERE/'train'/str(side)/'manifest.json',dict(code=sha(__file__),train=sha(path),archives={
            r['image_id']:get(HERE/'train'/str(side)/r['image_id']/'stamp.json')['archive'] for r in rows}))
    print('Ready',len(rows))
