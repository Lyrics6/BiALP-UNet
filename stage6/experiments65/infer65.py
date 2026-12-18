"""Overlapped sliding windows at original, 1024 and 512 resolution. Retain central tiles."""
from fit65 import *
from functools import lru_cache
MAPS=D/'scores'
@lru_cache(maxsize=48)
def weights(arm,f):
    path=path_for(arm,f)
    done=get(path/'done.json');cfg=get(path/'cfg.json')
    assert sha(path/'net.pt')==done['sha'] and cfg['source']==sha(D/'fit65.py')
    held={r['key'] for r in TRAIN if r['fold']==f}
    assert len(held)==12 and not held.intersection(done['seen'])
    net=net65()
    net.load_state_dict(torch.load(path/'net.pt',weights_only=True,map_location='cuda'))
    return net.eval()
def grid(shape):
    h,w=shape[:2];return round(w*1024/max(h,w)),round(h*1024/max(h,w))
@torch.inference_mode()
def predict_tiles(feat,options,fold,dims):
    # The actual full receptive field is about 44 wide. No internal padding seams.
    h,w=feat.shape[:2]
    step=320;pad=24;size=step+pad*2
    nh=(h+step-1)//step;nw=(w+step-1)//step
    a=torch.from_numpy(feat).cuda()
    x=F.pad(a,(0,0,pad,pad+nw*step-w,pad,pad+nh*step-h),value=128)
    xx=x.unfold(0,size,step).unfold(1,size,step).permute(0,1,3,4,2).reshape(-1,size,size,12)
    folds=[fold] if fold else list(range(1,6))
    for arm in options:
        g=gate65(arm)
        nets=[weights(arm,f) for f in folds]
        out=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,len(xx),8):
                v=(((xx[i:i+8].float()-128)/48)*g).permute(0,3,1,2)
                result=sum(net(v).float().sigmoid() for net in nets)/len(nets)
                out.append(result[:,:,pad:pad+step,pad:pad+step].contiguous())
        score=torch.cat(out).reshape(nh,nw,2,step,step).permute(0,3,1,4,2).reshape(nh*step,nw*step,2)[:h,:w]
        assert torch.isfinite(score).all()
        if 'H' not in arm:score[:,:,1]=0
        if (w,h)!=dims:
            score=score.permute(2,0,1).unsqueeze(0)
            if max(h,w)>1024:
                score=.65*F.interpolate(score,size=dims[::-1],mode='area')+.35*F.adaptive_max_pool2d(score,dims[::-1])
            else:score=F.interpolate(score,size=dims[::-1],mode='bilinear',align_corners=False)
            score=score[0].permute(1,2,0)
        yield arm,(score*255).round().byte().cpu().numpy()
def views(img,res,pc,fold,plan):
    dims=grid(img.shape)
    for scale,arms in plan:
        a=shrink(img,scale) if scale else img
        ft=view(a,res,pc)
        for arm,score in predict_tiles(ft,arms,fold,dims):
            yield arm+str(scale),score
        del ft
def prepare_case(r,plan):
    path=MAPS/r['key']
    path.mkdir(parents=True,exist_ok=True)
    todo=[(s,[a for a in arms if not (path/(a+str(s)+'.npy')).exists()]) for s,arms in plan]
    todo=[(s,arms) for s,arms in todo if arms]
    if not todo:return
    a=rgb(r)
    if 'idx' in r:
        l,t,w,h=r['box']
        pc=np.load(P/'maps'/(r['key']+'_z.npy'),mmap_mode='r')[:,:,13].astype('f')-128
        res=np.load(D/'residual'/(r['key']+'.npy')).astype('f')
    else:res,pc=extras(r)
    return path,grid(a.shape),[(s,arms,view(shrink(a,s) if s else a,res,pc)) for s,arms in todo]
def score_cases(rs,plan):
    with ThreadPoolExecutor(1) as pool:
        ready=pool.submit(prepare_case,rs[0],plan)
        for i,r in enumerate(rs):
            data=ready.result()
            if i+1<len(rs):ready=pool.submit(prepare_case,rs[i+1],plan)
            if data is None:continue
            path,dims,batches=data
            for scale,arms,ft in batches:
                for arm,score in predict_tiles(ft,arms,r['fold'],dims):
                    name=arm+str(scale)
                    f=path/(name+'.tmp.npy')
                    np.save(f,score)
                    f.replace(path/(name+'.npy'))
            del batches,ft,data
            if i%5==0 or i+1==len(rs):print(r['role'],i+1,round(time.time()-start,1))
if __name__=='__main__':
    setup()
    start=time.time()
    phase=sys.argv[1] if len(sys.argv)>1 else 'all'
    if phase in ('all','dev'):
        score_cases(TEST65[:60],[(1024,VARIANTS),(512,['S','HIDEF']),(0,['HI','HIDEF'])])
    if phase in ('all','ext'):
        score_cases(TEST65[60:],[(1024,['HIDEF','HI']),(0,['HIDEF'])])

