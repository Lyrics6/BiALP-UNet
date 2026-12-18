"""Single image inference. Use a new output folder, source images recognized by file digest."""
import argparse,subprocess
from core65 import *
from infer65 import views,grid
from repair65 import load_repair,repair
from selection65 import selected,context,NAMES as SELECTED65
from policy63 import *
from predict64 import network,pred
from baseline64 import replay
from final64 import final_masks
from types64 import save_types
from calibrate64 import calibrated
from infer63 import setup,load,gate,torch,scores,quantize
from predict import load_model
from inputs63 import read_rgb,canvas
def single(img,dest,reuse62=None):
    setup()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Use an empty output folder')
    if reuse62 is None:
        subprocess.run([sys.executable,'-X','utf8','-B',str(H/'run_image.py'),'--image',str(img),'--output',str(dest)],check=True)
    dest.mkdir(exist_ok=True,parents=True)
    upstream=reuse62 or dest
    info=get(upstream/'added.json')
    fold=info['fold']
    assert info['source']==sha(img)
    base=mask_at(upstream/'recall.png');field=mask_at(upstream/'field.png')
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
    old=mask_at(upstream/'base56/stable_native.png')
    seed,m,wide,d=replay([calc(k,True) for k in VOTES],calc('BCD',False),box,old,int(field.sum()))
    assert np.array_equal(base,old|native(m,old.shape))
    yy=mapping(len(old),h);xx=mapping(old.shape[1],w)
    by,bx=np.where(old)
    support=(np.bincount(yy[by]*w+xx[bx],minlength=w*h).reshape(h,w)/np.outer(np.bincount(yy),np.bincount(xx))).astype('f')
    folds=[fold] if fold else range(1,6)
    heat=torch.stack([pred(network(i),pix) for i in folds]).mean(0)
    heat=(heat*valid[:,:,:,None]*255).round().byte().cpu().numpy()[0,t:t+h,l:l+w]
    masks,_=final_masks(z=z[t:t+h,l:l+w],p=heat,fold=fold,seed=seed,m=m,wide=wide,d=d,support=support)
    seg=old|native(masks['balanced','ABC'],old.shape)
    Image.fromarray(np.uint8(seg)*255).save(dest/'base64.png')
    # Inference uses no TJDR labels, label-derived areas, or recorded probability maps.
    orig=decode(img)[:,:,::-1].copy()
    res=repair(load_repair(),torch.from_numpy(reduced(orig)[None]).cuda())[0].astype('f2').astype('f')
    features512=z[t:t+h,l:l+w]
    pc=features512[:,:,13].astype('f')-128
    v=dict(views(orig,res,pc,fold,[(1024,['HI','HIDEF']),(0,['HIDEF'])]))
    width,height=grid(orig.shape)
    iy=mapping(len(seg),height);ix=mapping(seg.shape[1],width)
    sy,sx=seg.nonzero()
    density=np.bincount(iy[sy]*width+ix[sx],minlength=width*height).reshape(height,width)
    prior=np.uint8(255*density/np.maximum(1,np.outer(np.bincount(iy),np.bincount(ix))))
    outs=selected(v,context(prior,heat,features512,wide,d),features512)
    result=dict(source=info['source'],fold=fold,base=int(seg.sum()),method=info['method'])
    for label in SELECTED65[1:]:
        full=seg|native(outs[label],seg.shape)
        Image.fromarray(np.uint8(full)*255).save(dest/('stage65_'+label+'.png'))
        if label=='joint':
            save_types(dest,full,heat)
            calibrated(dest,full,features512,heat,fold)
        result[label]=int(full.sum())
    dump(dest/'result.json',result)
    print(result)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',type=Path,required=True,help='Single file or folder of fundus photos')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reuse62',type=Path,help='Optional existing upstream 6.2 result for one identical file')
    opts=parser.parse_args()
    folder=opts.output.resolve()
    source=opts.image.resolve(strict=True)
    if source.is_file():single(source,folder,opts.reuse62)
    else:
        imgs=sorted(p for p in source.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff'))
        if not imgs or len({p.stem for p in imgs})!=len(imgs):raise ValueError('Require distinct stems and one or more images')
        for img in imgs:single(img,folder/img.stem)

