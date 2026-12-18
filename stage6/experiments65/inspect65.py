from adaptive65 import *
def inspect(r):
    prior,p,v,wide,old=cached(r)
    cx=context(prior,p,v,wide,old)
    selected=candidates(maps(r),cx)['tightL']
    masks=cv2.connectedComponentsWithStats(selected.astype('u1'),connectivity=8)
    n,z,st,_=masks
    a=np.load(AUD/(r['key']+'.npz'))
    rgb0=cv2.resize(v,prior.shape[::-1])
    rec=[]
    tp=a['truth'];free=a['free']
    for j in range(1,n):
        x,y,w,h,size=map(int,st[j])
        if size<90:continue
        sl=np.s_[y:y+h,x:x+w];m=z[sl]==j
        q=rgb0[sl][m].astype(float)-128
        avg=q.mean(0)
        features=[round(float(f),2) for f in [cx['frac']*100,cx['legacy'][sl][m].mean(),cx['support'][sl][m].mean(),cx['distance'][sl][m].min(),avg[0],avg[1],avg[3],avg[4],avg[6],avg[10],avg[13],q[:,3].std()]]
        rec.append([r['key'],size,round(float(tp[sl][m].sum()/max(1,free[sl][m].sum())),2),*features])
    return rec
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        rs=[t for b in pool.map(inspect,[r for r in TEST65 if r['role']!='DDR84']) for t in b]
    dump(D/'regions.json',rs)
    print(len(rs))

