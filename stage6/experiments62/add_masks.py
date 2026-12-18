"""Replay on stored base predictions or add scores to a new 5.6 run."""
from combine import *
from predict import setup,load_model,scores,quantize
import torch
def apply(img,base_dir,field_path,dest):
    setup()
    sig=sha(img)
    meta=get(base_dir/'summary.json')
    assert meta['source']==sig and meta['stable_digest']==sha('stage5/stable56/stable.json')
    assert meta['primary']=='balanced_ML'
    old=mask_at(base_dir/'stable_native.png')
    field=mask_at(field_path)
    assert old.shape==field.shape and not (old&~field).any()
    t=[r for r in sources() if r['role']=='TJ' and r['digest']==sig]
    fold=t[0]['fold'] if t else 0
    x,valid,box=features(decode(img)[:,:,::-1].copy())
    x0,y0,w,h=box
    z=torch.full((1,512,512,8),128,device='cuda',dtype=torch.uint8)
    z[0,y0:y0+h,x0:x0+w]=torch.from_numpy(x).cuda()
    ok=torch.zeros((1,512,512),device='cuda',dtype=torch.uint8)
    ok[0,y0:y0+h,x0:x0+w]=torch.from_numpy(valid).cuda()
    arrays=[]
    for arm in VOTES:
        models=[fold] if fold else range(1,6)
        if 'A' not in arm:models=[0]
        preds=[scores(load_model(arm,k),z,'B' in arm) for k in models]
        s=quantize(torch.stack(preds).mean(0),ok)[0]
        sel=str(fold if 'A' in arm else 0) if fold else 'ensemble'
        cuts=get(SCORES/arm/'done.json')['thresholds'][sel]['cuts']
        arrays.append((s,cuts))
    outputs=merge(arrays,box,old,field)
    rec=dict(source=sig,fold=fold,method='OOF' if fold else 'ensemble',baseline=int(old.sum()))
    for name in ['recall','size65','vote']:
        pred=old|native(outputs[name],old.shape)
        rec[name]=int(pred.sum())
        Image.fromarray(np.uint8(pred)*255).save(dest/(name+'.png'))
    dump(dest/'added.json',rec)
    print(rec)
if __name__=='__main__':
    img,dest=map(Path,sys.argv[1:])
    apply(img,dest/'base56',dest/'field.png',dest)
