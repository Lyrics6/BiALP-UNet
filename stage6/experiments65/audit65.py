"""Exact scoring on the original native grid. Generate label-only evaluation arrays."""
from core65 import *
from baseline64 import old_mask,native,mapping
from final64 import final_masks,inputs
AUD=D/'audit'
prior={r['id']:r for r in table(P/'final/photos.csv') if r['level']=='balanced' and r['arm']=='ABC'}
weak={(r['id'],r['kind'],int(r['index'])) for r in table(BASE/'lesions.csv') if r['kind']=='HE' and int(r['low6'])}
def handle(r):
    k=r['key']
    old,field=old_mask(r)
    if r['role']=='TJ':base=mask_at(P/'final/cases'/k/'stage64_balanced_ABC.png')
    else:base=old|native(final_masks(**inputs(r))[0]['balanced','ABC'],old.shape)
    gt=np.zeros_like(base)
    h,w=base.shape
    W,L=round(w*1024/max(h,w)),round(h*1024/max(h,w))
    iy=mapping(h,L)*W;ix=mapping(w,W)
    def count(b):
        y,x=np.where(b)
        return np.bincount(iy[y]+ix[x],minlength=L*W).reshape(L,W)
    area=np.outer(np.bincount(iy//W),np.bincount(ix));core=count(base)
    entries=[];index=[];cell=[];amount=[]
    if r['ann']:
        for kind,m in zip(KINDS,labels(r)):
            gt|=m
            if r['role']!='TJ':continue
            n,z,st,_=cv2.connectedComponentsWithStats(m.astype('u1'),connectivity=8)
            for j in range(1,n):
                x,y,bw,bh,a=map(int,st[j])
                sl=np.s_[y:y+bh,x:x+bw]
                block=(z[sl]==j)
                hit=int(np.sum(block&base[sl]))
                dy,dx=np.where(block&~base[sl])
                ids,cnt=np.unique(iy[dy+y]+ix[dx+x],return_counts=True)
                index.extend([len(entries)]*len(ids));cell.extend(ids);amount.extend(cnt)
                size=2*math.sqrt(a/math.pi)*960/max(h,w)
                entries.append(dict(id=k,fold=r['fold'],kind=kind,index=j,area=a,before=hit,diameter=size,
                    large=int(kind in ['HE','SE'] and size>50),weak=int((k,kind,j) in weak),x=x,y=y,w=bw,h=bh))
            del z
    truth=count(gt&~base);free=area-core
    tp=int(gt[base].sum());fp=int(base.sum())-tp
    assert [tp,fp,field,int(gt.sum())]==[int(prior[k][z]) for z in ['tp','fp','field','gt']],k
    assert (free>=truth).all() and area.max()<256
    # support is the only output read in inference. No labels are needed to compute it.
    np.save(AUD/(k+'_prior.npy'),np.uint8(255*core/np.maximum(area,1)))
    np.savez_compressed(AUD/(k+'.npz'),free=free.astype('u1'),truth=truth.astype('u1'),ref=np.array([tp,fp,field,gt.sum()]),
      idx=np.array(index,'i4'),cells=np.array(cell,'i4'),counts=np.array(amount,'i4'))
    dump(AUD/(k+'.json'),entries)
    return len(entries)
if __name__=='__main__':
    AUD.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        total=0
        for i,n in enumerate(pool.map(handle,TEST65),1):
            total+=n
            if i%40==0:print(i,total)
        assert total==2165
    print('verified',len(prior))

