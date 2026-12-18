"""Replay historical DDR and normal review panels with identical gates."""
from inputs63 import *
from fusion63 import *
from review import data
from infer63 import load,setup,scores,gate,quantize,torch
from predict import load_model
from policy63 import proposals
def main():
    setup()
    tasks=data()
    known=set(r['sha'] for r in get('adaptive_pca_3/training.json')['fit'])
    assert not known.intersection({sha(r[1]) for r in tasks})
    mat=np.load(OUT/'normal_pca.npz')['matrix']
    def prepare(task):
        key,p,*_=task
        rgb=read_rgb(p)
        z,valid,(x,y,w,h)=features63(rgb,mat)
        v=np.full((512,512,16),128,'u1')
        ok=np.zeros((512,512),'u1')
        v[y:y+h,x:x+w]=z;ok[y:y+h,x:x+w]=valid
        return v,ok,(x,y,w,h)
    with ThreadPoolExecutor(4) as pool:
        pix,valid,boxes=zip(*pool.map(prepare,tasks))
    pixels=torch.from_numpy(np.stack(pix)).cuda()
    ok=torch.from_numpy(np.stack(valid)).cuda()
    sets={}
    for legacy,arm in [(True,a) for a in VOTES]+[(False,a) for a in VAR]:
        key=('old_' if legacy else 'new_')+arm
        directory=OUT/'review_cache'
        directory.mkdir(exist_ok=True)
        f=directory/(key+'.npy')
        if legacy:
            cuts=get(H/'scores'/arm/'done.json')['thresholds']['ensemble']['cuts']
        else:cuts=get(OUT/'scores'/arm/'done.json')['cuts']['ensemble']
        if not f.exists():
            inp=pixels[:,:,:,:8].contiguous() if legacy else torch.where(gate(arm),pixels,128)
            models=[load_model(arm,k) for k in (range(1,6) if 'A' in arm else [0])] if legacy else [load(arm,i) for i in range(1,6)]
            res=[]
            for i in range(0,len(tasks),6):
                s=torch.stack([scores(net,inp[i:i+6],'B' in arm or not legacy) for net in models]).mean(0)
                res.append(quantize(s,ok[i:i+6]))
            np.save(f,np.concatenate(res))
            print(key,flush=True)
        sets[key]=(np.load(f,mmap_mode='r'),cuts)
    # The 6.2 and 6.3 arm letters have different meanings.
    previous={r['id']:r for r in table(H/'review.csv') if r['arm']=='recall'}
    def check(i):
        k,p,ann,path,size,_=tasks[i]
        old=mask_at(path)
        box=boxes[i]
        x,y,w,h=box
        def get_pair(key):
            s,cuts=sets[key]
            return s[i],cuts
        src=[get_pair('old_'+a) for a in VOTES]
        base=old|native(merge(src,box,old,np.int64(size))['recall'],old.shape)
        gt=np.zeros_like(base)
        for f in ann.values():gt|=mask_at(f)
        g=int(gt.sum());tp=int(gt[base].sum());npred=int(base.sum())
        assert (tp,npred-tp)==tuple(int(previous[k][v]) for v in ('tp','fp')),k
        e=evidence(src,box)
        masks={a:adapt(e,a) for a in ['strong','A','loose']}
        masks['base']=np.zeros_like(masks['A'])
        ns=[]
        for arm in VAR:
            s,cuts=get_pair('new_'+arm)
            if arm in ['D','BD','CD','BCD']:ns.append(s[y:y+h,x:x+w].astype('f')/max(cuts[-1],1))
            masks[arm]=addition(e,s,cuts,box,False)
            masks['A'+arm]=masks[arm]|masks['A']
        masks.update(guard63(e,base,np.int64(size),box,ns))
        masks.update(proposals(e,box,base,size,*get_pair('new_BCD')))
        iy=mapping(base.shape[0],h)*w;ix=mapping(base.shape[1],w)
        def counts(m):
            yy,xx=np.where(m)
            return np.bincount(iy[yy]+ix[xx],minlength=h*w)
        free=np.outer(np.bincount(iy//w),np.bincount(ix)).ravel()-counts(base)
        true=counts(gt&~base)
        rows=[]
        for name,m in masks.items():
            idx=np.flatnonzero(m)
            t=tp+int(true[idx].sum());a=npred+int(free[idx].sum())
            rows.append(dict(id=k,arm={'plain':'ctrl','Aplain':'A+'}.get(name,name),group='DDR84' if ann else 'normal32',tp=t,fp=a-t,
                         recall=t/max(1,g),precision=t/max(1,a),dice=2*t/max(1,g+a),fp_area=(a-t)/size))
        return rows
    with ThreadPoolExecutor(3) as pool:
        rs=[row for result in pool.map(check,range(len(tasks))) for row in result]
    write(OUT/'review.csv',rs)
    agg=[]
    for name in dict.fromkeys(r['arm'] for r in rs):
        d=[r for r in rs if r['arm']==name and r['group']=='DDR84']
        n=[r for r in rs if r['arm']==name and r['group']=='normal32']
        assert len(d)==84 and len(n)==32
        agg.append(dict(arm=name,**{k:mean(d,k) for k in ['recall','precision','dice','fp_area']},normal32=mean(n,'fp_area')))
        print(name,*[round(v*100,3) for v in list(agg[-1].values())[1:]])
    write(OUT/'review_summary.csv',agg)
if __name__=='__main__':main()

