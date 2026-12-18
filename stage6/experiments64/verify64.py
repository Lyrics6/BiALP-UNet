"""Native mask replay, all combinations, and auxiliary classification at matched annotations."""
from final64 import *
from types64 import save_types
from collections import Counter
FD=P/'final'
def verify(r):
    k=r['key']
    v=inputs(r)
    masks,_=final_masks(**v)
    old,field=old_mask(r)
    label=labels(r) if r['ann'] else []
    target=np.zeros_like(old)
    for a in label:target|=a
    dest=FD/'cases'/k
    if r['role']=='TJ':dest.mkdir(exist_ok=True,parents=True)
    checks=0
    classrows=[]
    for level,arm in [('balanced','base'),('balanced','AB'),('balanced','ABC'),('moderate','ABC'),('full','ABC')]:
        m=masks[level,arm]
        seg=old|native(m,old.shape)
        row=stats[k,level,arm]
        assert (int(seg.sum()),int(target[seg].sum()))==(int(row['tp'])+int(row['fp']),int(row['tp']))
        checks+=1
        if r['role']!='TJ':continue
        name='stage63_guard' if arm=='base' else 'stage64_'+level+'_'+arm
        if arm=='base':
            assert np.array_equal(seg,mask_at(OUT/'policy/guard'/(k+'.png')))
        else:
            Image.fromarray(np.uint8(seg)*255).save(dest/(name+'.png'),compress_level=3)
        if arm=='ABC' and level=='balanced':
            typed=save_types(dest,seg,v['p'])
            for kind,truth in zip(KINDS,label):
                n,z,st,_=cv2.connectedComponentsWithStats(np.uint8(truth),connectivity=8)
                for j in range(1,n):
                    x,y,w,h,area=map(int,st[j])
                    clip=np.s_[y:y+h,x:x+w]
                    freq=np.bincount(typed[clip][z[clip]==j],minlength=6)
                    hit=int(freq[1:].sum())
                    tag='miss' if not hit else (KINDS+['uncertain'])[int(freq[1:].argmax())]
                    large=kind in ['HE','SE'] and area>math.pi*(max(truth.shape)*25/960)**2
                    classrows.append(dict(id=k,fold=r['fold'],kind=kind,index=j,area=area,large=int(large),hit=hit,suggested=tag,correct=int(tag==kind)))
                del z
    return checks,classrows
if __name__=='__main__':
    stats={(r['id'],r['level'],r['arm']):r for r in table(FD/'photos.csv')}
    assert len(stats)==212*24
    count=0;types=[]
    with ThreadPoolExecutor(3) as pool:
        for i,(n,cls) in enumerate(pool.map(verify,TEST),1):
            count+=n;types.extend(cls)
            if i%50==0:print(i)
    assert len(types)==2165 and sum(v['hit']>0 for v in types)==1815
    write(FD/'suggestions.csv',types)
    summary=[]
    for group in ['all','large']:
        for k in KINDS:
            t=[v for v in types if v['kind']==k and (group=='all' or v['large'])]
            if not t:continue
            c=Counter(v['suggested'] for v in t)
            summary.append(dict(group=group,reference=k,n=len(t),hit=len(t)-c['miss'],correct=c[k],**{a:c[a] for a in KINDS+['uncertain','miss']}))
            print(group,k,len(t),c)
    write(FD/'type_matrix.csv',summary)
    folds=[]
    for fold in range(1,6):
        for a in ARMS:
            sel=[r for r in stats.values() if int(r['fold'])==fold and r['level']=='balanced' and r['arm']==a]
            assert len(sel)==12
            folds.append(dict(fold=fold,arm=a,touched=sum(int(r['touched']) for r in sel),**{c:mean(float(r[c]) for r in sel) for c in ['recall','precision','dice','fp_area']}))
    write(FD/'folds.csv',folds)
    print('verified',count)
    dump(FD/'checks.json',dict(images=count,split=sha(H/'split.json'),source=sha(OUT/'policy/summary.csv'),models=[sha(P/'models'/('multi_'+str(f))/'net.pt') for f in range(1,6)],files={p.name:sha(p) for p in list(P.glob('*.py'))+list(FD.glob('*.csv'))}))

