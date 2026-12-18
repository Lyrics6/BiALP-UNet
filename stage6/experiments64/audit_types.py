from calibrate64 import *
from collections import Counter
FD=P/'final'
def case(r):
    k=r['key']
    x,y,w,h=r['box']
    z=image16(r)[0][y:y+h,x:x+w]
    p=np.load(Q/(k+'.npy'))[0]
    dest=FD/'cases'/k
    seg=mask_at(dest/'stage64_balanced_ABC.png')
    a=calibrated(dest,seg,z,p,r['fold'])
    assert np.array_equal(a>0,seg)
    result=[]
    for typ,m in zip(KINDS,labels(r)):
        n,b,st,_=cv2.connectedComponentsWithStats(np.uint8(m),connectivity=8)
        counts=np.bincount(b[m]*6+a[m],minlength=n*6).reshape(n,6)
        for j in range(1,n):
            tag=(KINDS+['uncertain'])[counts[j,1:].argmax()] if counts[j,1:].sum() else 'miss'
            result.append((k,typ,j,tag))
    return result
if __name__=='__main__':
    rs=[r for r in get(P/'records.json') if r['role']=='TJ']
    with ThreadPoolExecutor(3) as pool:
        lookup={(k,t,j):tag for v in pool.map(case,rs) for k,t,j,tag in v}
    assert len(lookup)==2165
    rows=table(FD/'suggestions.csv')
    for r in rows:
        s=lookup[r['id'],r['kind'],int(r['index'])]
        assert (s=='miss')==(r['suggested']=='miss')
        r['calibrated']=s
    write(FD/'calibrated.csv',rows)
    summary=[]
    for group in ['all','large']:
        for k in KINDS:
            t=[r for r in rows if r['kind']==k and (group=='all' or int(r['large']))]
            if not t:continue
            c=Counter(v['calibrated'] for v in t)
            print(group,k,c)
            summary.append(dict(group=group,reference=k,n=len(t),hit=len(t)-c['miss'],correct=c[k],**{a:c[a] for a in KINDS+['uncertain','miss']}))
    write(FD/'type_calibrated.csv',summary)

