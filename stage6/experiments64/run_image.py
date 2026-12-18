"""Single image inference. Use a new output folder, source images recognized by file digest."""
import argparse,subprocess
from common64 import *
from policy63 import *
from predict64 import network,pred
from baseline64 import replay
from final64 import final_masks
from types64 import save_types
from calibrate64 import calibrated
from infer63 import setup,load,gate,torch,scores,quantize
from predict import load_model
from inputs63 import read_rgb,canvas
def single(img,dest):
    setup()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Use an empty output folder')
    subprocess.run([sys.executable,'-X','utf8','-B',str(H/'run_image.py'),'--image',str(img),'--output',str(dest)],check=True)
    info=get(dest/'added.json')
    fold=info['fold']
    assert info['source']==sha(img)
    base=mask_at(dest/'recall.png');field=mask_at(dest/'field.png')
    rgb=read_rgb(img)
    _,valid,(l,t,w,h)=features(rgb)
    ok=np.zeros((512,512),'u1')
    ok[t:t+h,l:l+w]=valid
    valid=torch.from_numpy(ok).cuda()[None]
    z=canvas(rgb,np.load(OUT/'normal_pca.npz')['matrix'])
    pix=torch.from_numpy(z).cuda()[None]
    def calc(arm,legacy):
        mixed=not legacy or 'A' in arm
        ids=([fold] if fold else range(1,6)) if mixed else [0]
        data=pix[:,:,:,:8].contiguous() if legacy else torch.where(gate(arm),pix,128)
        ps=[scores(load_model(arm,i) if legacy else load(arm,i),data,not legacy or 'B' in arm) for i in ids]
        s=quantize(torch.stack(ps).mean(0),valid)[0]
        tag=str(fold if mixed else 0) if fold else 'ensemble'
        if legacy:cuts=get(H/'scores'/arm/'done.json')['thresholds'][tag]['cuts']
        else:cuts=get(OUT/'scores'/arm/'done.json')['cuts'][tag]
        return s,cuts
    box=(l,t,w,h)
    old=mask_at(dest/'base56/stable_native.png')
    seed,m,wide,d=replay([calc(k,True) for k in VOTES],calc('BCD',False),box,old,int(field.sum()))
    assert np.array_equal(base,old|native(m,old.shape))
    yy=mapping(len(old),h);xx=mapping(old.shape[1],w)
    by,bx=np.where(old)
    support=(np.bincount(yy[by]*w+xx[bx],minlength=w*h).reshape(h,w)/np.outer(np.bincount(yy),np.bincount(xx))).astype('f')
    folds=[fold] if fold else range(1,6)
    heat=torch.stack([pred(network(i),pix) for i in folds]).mean(0)
    heat=(heat*valid[:,:,:,None]*255).round().byte().cpu().numpy()[0,t:t+h,l:l+w]
    masks,_=final_masks(z=z[t:t+h,l:l+w],p=heat,fold=fold,seed=seed,m=m,wide=wide,d=d,support=support)
    output=dict(source=sha(img),fold=fold)
    for level,arm in [('balanced','base'),('balanced','AB'),('balanced','ABC'),('moderate','ABC'),('full','ABC')]:
        seg=old|native(masks[level,arm],old.shape)
        label='stage63_guard' if arm=='base' else 'stage64_'+level+'_'+arm
        Image.fromarray(np.uint8(seg)*255).save(dest/(label+'.png'))
        output[label]=int(seg.sum())
        if arm=='ABC':
            td=dest/level
            td.mkdir(exist_ok=True)
            save_types(td,seg,heat)
            calibrated(td,seg,z[t:t+h,l:l+w],heat,fold)
    dump(dest/'stage64.json',output)
    print(output)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    single(args.image.resolve(strict=True),args.output.resolve())



