"""Single image inference. Use a new output folder, source images recognized by file digest."""
import argparse,subprocess
from policy63 import *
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
    e=evidence([calc(k,True) for k in VOTES],box)
    out=proposals(e,box,base,int(field.sum()),*calc('BCD',False))
    summary=dict(source=sha(img),fold=fold,baseline=int(base.sum()))
    for name,mask in out.items():
        if name=='base':continue
        p=base|native(mask,base.shape)
        path=dest/('stage63_'+name+'.png')
        Image.fromarray(np.uint8(p)*255).save(path)
        summary[name]=int(p.sum())
    dump(dest/'stage63.json',summary)
    print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    single(args.image.resolve(strict=True),args.output.resolve())

