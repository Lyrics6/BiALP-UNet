"""Capped supplement: retain the original 6.4 predictions. Test three operating points and controls."""
from adaptive65 import *
def protect(v,cx,z):
    raw=candidates(v,cx)
    f=cx['frac'];n=cx['n']
    # Use the predicted density of the old mask and spatial extent of distinct candidates.
    count=cv2.connectedComponents(np.uint8(cx['prior']>.3),connectivity=8)[0]-1
    dense=(f>.011 and count>=55) or count>130
    sparse=f<.003 or count<20
    broad_mask=raw['low']|broad(v,cx,smart(v,cx)[1])
    vals=cv2.resize(z[:,:,[3,4,6,13]].copy(),cx['prior'].shape[::-1]).astype('f')-128
    num,cc,stats,_=cv2.connectedComponentsWithStats(np.uint8(broad_mask),connectivity=8)
    approved=[]
    for j in range(1,num):
        x,y,w,h,area=map(int,stats[j]);sl=np.s_[y:y+h,x:x+w];m=cc[sl]==j
        if area<90 or min(w,h)<7 or area<.2*w*h:continue
        small,medium,red,pca=vals[sl][m].mean(0)
        texture=vals[sl][:,:,0][m].std()
        distance=cx['distance'][sl][m].min()
        # Exclude bright glare, smooth shadows, grid-edge spikes and long vessel fragments.
        dark=(medium< -8 and red< -5 and small< -2 and pca>4 and texture>3.8)
        supported=distance<5 and cx['legacy'][sl][m].mean()>.59 and texture<27
        if not dark and not (dense and supported):continue
        quality=(.40*cx['legacy'][sl][m].mean()+.30*min(1.,-red/65)+.17*min(1.,-small/8)+.13*min(1.,pca/28))
        if quality<.50 and not supported:continue
        approved.append((quality,j))
    order=sorted(approved,reverse=True)
    bestmask=np.zeros_like(broad_mask)
    for quality,j in order:
        if bestmask.sum()+stats[j,4]>n*(.005 if dense else .0025) and bestmask.any():continue
        bestmask|=cc==j
    rank=.56*v['HIDEF1024'][:,:,0]+.44*v['HIDEF0'][:,:,0]+np.clip(10*cx['legacy'],0,8)
    def limit(m,amount):
        ids=np.flatnonzero(m)
        cap=round(n*amount)
        if len(ids)<=cap:return m
        cand=rank.ravel()[ids]
        out=np.zeros_like(m)
        out.ravel()[ids[np.argpartition(-cand,cap-1)[:cap]]]=True
        return out
    out={'base':np.zeros_like(bestmask)}
    # Control isolated false regions on sparsely predicted images.
    for name,arm,cap in [('conservative','tight',.00042),('balanced','regular',.0008),('sensitive','relaxed',.0013),('max','search',.002)]:
        key=arm if dense else 'tight' if sparse else ('regular' if name in ('sensitive','max') else 'tight')
        dots=raw[key]
        if not dense:
            dots=dots&((cx['distance']<28)|(cx['legacy']>.59)|(v['HIDEF0'][:,:,1]>145))
        shape=limit(bestmask,(.004 if dense else cap))
        out[name]=dots|shape
        out[name+'_dots']=dots
        out[name+'_area']=shape
    out['unfiltered']=raw['regularL']
    return out
def one(r):
    k=r['key']
    limit=time.monotonic()+720
    while not (MAPS/k/'HIDEF0.npy').exists():
        if time.monotonic()>limit:raise TimeoutError(k)
        time.sleep(1)
    src=cached(r)
    masks=protect(maps(r),context(*src),src[2])
    return evaluate(r,masks)
if __name__=='__main__':
    rows=[];rec=[]
    with ThreadPoolExecutor(3) as pool:
        for i,(a,b) in enumerate(pool.map(one,TEST65),1):
            rows+=a;rec+=b
            if i%30==0:print(i)
            if i==128:report(D/'precheck',rows,rec)
    report(D/'final',rows,rec)

