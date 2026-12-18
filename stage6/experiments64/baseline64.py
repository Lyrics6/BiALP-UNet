from common64 import *
from policy63 import proposals,evidence,new_values,old_values
from combine import VOTES,merge,native,mapping
Q=P/'maps'
R=P/'base'
RECORDS=get(P/'records.json')
TEST=[r for r in RECORDS if r['role']!='cal']
REF={r['id']:r for f in ['policy/photos.csv','review.csv'] for r in table(OUT/f) if r['arm']=='guard'}
def old_mask(r):
    if 'idx' in r:return mask_at(r['base']),int(r['field'])
    folder=BASE if r['role']=='TJ' else ROOT/'closure57'
    d=folder/'runs'/r['key']
    return mask_at(d/'stable_native.png'),int(mask_at(d/'field.png').sum())
def ground(r,shape):
    return labels(r) if r['ann'] else []
def replay(src,new,box,old,field):
    m=merge(src,box,old,np.int64(field))['recall']>0
    base=old|native(m,old.shape)
    e=evidence(src,box)
    opts=proposals(e,box,base,field,*new)
    l,t,w,h=box
    d=np.mean([s[t:t+h,l:l+w].astype('f')/max(1,c[-1]) for s,c in src[3:]],0)
    return m|opts['guard'],m,opts['ABCD_open'],d
def make(r):
    k=r['key'];box=r['box']
    old,f=old_mask(r)
    if 'idx' in r:
        def take(prefix,a):
            return np.load(OUT/'review_cache'/(prefix+'_'+a+'.npy'),mmap_mode='r')[r['idx']]
        src=[(take('old',a),get(H/'scores'/a/'done.json')['thresholds']['ensemble']['cuts']) for a in VOTES]
        new=take('new','BCD'),get(OUT/'scores/BCD/done.json')['cuts']['ensemble']
    else:src=old_values(r);new=new_values(r,'BCD')
    seed,m,wide,d=replay(src,new,box,old,f)
    base=old|native(seed,old.shape)
    if r['role']=='TJ':assert np.array_equal(base,mask_at(OUT/'policy/guard'/(k+'.png')))
    gt=np.zeros_like(old)
    for a in ground(r,old.shape):gt|=a
    tp=int(gt[base].sum());fp=int(base.sum())-tp
    assert (tp,fp)==tuple(int(REF[k][a]) for a in ('tp','fp')),k
    h,w=seed.shape
    iy=mapping(len(old),h)*w;ix=mapping(old.shape[1],w)
    def count(a):
        y,x=a.nonzero()
        return np.bincount(iy[y]+ix[x],minlength=w*h).reshape(h,w)
    a=count(old)
    total=np.outer(np.bincount(iy//w),np.bincount(ix))
    free=total-a;truth=count(gt&~old)
    support=(a/total).astype('f')
    np.savez_compressed(R/(k+'.npz'),seed=seed,m=m,wide=wide,d=d,support=support,free=free.astype('i4'),truth=truth.astype('i4'),fixed=np.array([old.sum(),gt[old].sum(),gt.sum(),f]))
    return dict(id=k,group=r['role'],tp=tp,fp=fp)
if __name__=='__main__':
    R.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        a=[]
        for i,r in enumerate(pool.map(make,TEST),1):
            a.append(r)
            if i%40==0:print(i)
    assert len(a)==212
    write(P/'baseline.csv',a)

