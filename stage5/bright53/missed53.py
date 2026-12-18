"""Read-only diagnostic of missed components. No refitting or prediction changes."""
from trial53 import *
def diagnose(r):
    rid=r['image_id']
    _,t,gt,labels,f,base=readv53(r,'native')
    idx=t['idx']
    z=t['score']
    n,ids,stat,centers=cv2.connectedComponentsWithStats(np.uint8(labels['EX']))
    diameter=2*np.sqrt(stat[:,4]/np.pi)*960/max(f.shape)
    tiny=np.flatnonzero((diameter<=3)&(np.bincount(ids[labels['EX']&f],minlength=n)>0))
    with np.load(C53/rid/'native.npz') as a:
        peaks=np.zeros((2,n),'f')
        for k,src in enumerate(['A','B']):np.maximum.at(peaks[k],ids.ravel()[a['idx']],a[src])
    pos=ids.ravel()[idx]
    vmax=np.full(n,-1,np.int16)
    np.maximum.at(vmax,pos,z)
    seed=base.copy()
    seed.ravel()[idx[z>cut]]=True
    dist=cv2.distanceTransform(np.uint8(~seed),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    eligible=labels['EX']&f
    distmin=np.full(n,np.inf)
    np.minimum.at(distmin,ids[eligible],dist[eligible])
    distmin*=960/max(f.shape)
    support=seed.copy()
    connected={}
    for low in (913,700,500,0,-1):
        support.ravel()[idx[z>low]]=True
        nc,regions=cv2.connectedComponents(np.uint8(support))
        has_seed=np.zeros(nc,bool)
        has_seed[regions[seed]]=True
        connected[low]=np.bincount(ids[eligible&has_seed[regions]],minlength=n)
    out=[]
    for q in missed[rid]:
        j=q['index']
        assert distmin[j]>0 and vmax[j]<=cut
        assert (vmax[j]>913)==bool(q['dice_V'])
        delta=np.linalg.norm(centers[tiny]-centers[j],axis=1)*960/max(f.shape)
        out.append(dict(image=rid,index=j,diameter960=q['diameter'],max_score=int(vmax[j]),nearest960=float(distmin[j]),
                    local_peak=float(peaks[0,j]),unet_peak=float(peaks[1,j]),nearby10=int((delta<=10).sum()-1),nearby20=int((delta<=20).sum()-1),
                    hit_ABC=int(q['standard_ABC']>0),**{'reachable_'+str(k):int(v[j]>0) for k,v in connected.items()}))
    return out
if __name__=='__main__':
    fx.prior.init()
    cut=get(R53/'verifier_selection.json')['cuts']['standard']['V']
    assert cut==947
    missed={}
    for q in get(R53/'combined_lesions.json'):
        if q['kind']=='EX' and q['scale']=='tiny' and not q['standard_V']:missed.setdefault(q['id'],[]).append(q)
    with ThreadPoolExecutor(2) as pool:rows=sum(pool.map(diagnose,[r for r in cases51() if r['image_id'] in missed]),[])
    assert len(rows)==499
    write53('missed_tiny_EX.csv',rows)
    def report(rr):
        z=np.array([r['max_score'] for r in rr])
        d=np.array([r['nearest960'] for r in rr])
        return dict(count=len(rr),no_candidate=int((z<0).sum()),score_gt={str(c):int((z>c).sum()) for c in [913,850,700,500]},
            distance_le={str(c):int((d<=c).sum()) for c in [1,2,3,5,10]},
            reachable={str(c):sum(r['reachable_'+str(c)] for r in rr) for c in [913,700,500,0,-1]},
            adjacent10=sum(r['nearby10']>=1 for r in rr),cluster20=sum(r['nearby20']>=2 for r in rr),
            strong_unet=sum(r['unet_peak']>=.55 for r in rr),abc=sum(r['hit_ABC'] for r in rr))
    result={'all':report(rows),'by_photo':{rid:report([r for r in rows if r['image']==rid]) for rid in sorted(missed,key=lambda k:-len(missed[k]))}}
    save(R53/'missed_tiny_EX.json',result)
    print(result['all'])
    print(list(result['by_photo'].items())[:3])
