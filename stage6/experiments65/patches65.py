from core65 import *
N=96
BANK=D/'patches'
def view(a,res,pca):
    h,w=a.shape[:2]
    R,G,B=cv2.split(a.astype('f'))
    ok=((G>8)&(R>22)).astype('f')
    def bg(g,k):
        return cv2.blur(g*ok,(k,k))/np.maximum(.04,cv2.blur(ok,(k,k)))
    def ext(s):return cv2.resize(s,(w,h))
    small=G-bg(G,11)
    medium=G-bg(G,43)
    color=(G-R)-bg(G-R,41)
    p=ext(pca)
    base=[(R-130)*.65,(G-65),small*6,medium*4,color*4,p*4]
    # Large scale background estimates and closing at 256 wide.
    g=cv2.resize(G,(256,256),interpolation=cv2.INTER_AREA)
    v=cv2.resize(ok,(256,256))
    def mean2(n):
        return cv2.blur(g*v,(n,n))/np.maximum(.03,cv2.blur(v,(n,n)))
    closure=cv2.morphologyEx(g,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19)))
    base.extend([ext(mean2(25)-g)*5,ext(mean2(65)-g)*3,ext(closure-g)*5-18])
    base.extend([ext(res[:,:,0])*62,ext(res[:,:,1])*56,ext(res.mean(2))*44+p*2])
    feat=np.empty((h,w,len(base)),'u1')
    for j,b in enumerate(base):feat[:,:,j]=np.clip(b*ok+128,0,255)
    return feat
def extras(r):
    key=r['key']
    res=np.load(D/'residual'/(key+'.npy')).astype('f')
    l,t,w,h=get(CACHE/(key+'.json'))['box']
    pc=np.load(DATA/(key+'.npy'),mmap_mode='r')[t:t+h,l:l+w,5].astype('f')-128
    return res,pc
def centers(ms,img):
    result=[]
    h,w=ms[0].shape
    for kind,m in enumerate(ms):
        n,z,stats,coords=cv2.connectedComponentsWithStats(np.uint8(m),connectivity=8)
        for j in range(1,n):
            x,y,bw,bh,area=map(int,stats[j])
            if area<2:continue
            d=math.sqrt(4*area/math.pi)*960/max(h,w)
            u,v=map(round,coords[j])
            if z[v,u]!=j:
                yy,xx=np.where(z[y:y+bh,x:x+bw]==j)
                i=np.argmin((xx+x-u)**2+(yy+y-v)**2)
                u,v=int(xx[i]+x),int(yy[i]+y)
            diff=999
            if d>=4 and kind<2:
                pad=round(max(h,w)/110)
                sl=np.s_[max(0,y-pad):y+bh+pad,max(0,x-pad):x+bw+pad]
                region=z[sl];green=img[sl][:,:,1]
                values=green[(region==0)&(green>10)]
                if len(values)>8:diff=abs(float(np.median(values))-float(np.median(green[region==j])))
            result.append((kind,u,v,d,diff))
    return result
def build(r):
    key=r['key']
    rand=random.Random(6513+int(r['digest'][:7],16))
    path=BANK/(key+'.npy')
    a=rgb(r);h,w=a.shape[:2]
    ms=labels(r)
    points=centers(ms,a)
    union=np.logical_or.reduce(ms)
    del ms
    weak=[v for v in points if v[-1]<=8]
    tiny=[v for v in points if v[3]<15]
    big=[v for v in points if v[3]>20]
    res,pc=extras(r)
    rows=[];patches=[]
    for scale in [1024,0]:
        im=shrink(a,scale) if scale else a
        height,width=im.shape[:2]
        sf=width/w
        ft=view(im,res,pc)
        target=cv2.resize(union.astype('f'),(width,height),interpolation=cv2.INTER_AREA)
        centers_map=np.zeros((height,width),'f')
        importance=np.zeros_like(centers_map)
        for kind,cx,cy,d,diff in points:
            x=min(width-1,int((cx+.5)*width/w));y=min(height-1,int((cy+.5)*height/h))
            sigma=np.clip(d*max(height,width)/960*.16,1.6,5.)
            radius=int(sigma*3)
            u=max(0,x-radius);v=max(0,y-radius);sl=np.s_[v:y+radius+1,u:x+radius+1]
            yy,xx=np.ogrid[v:min(height,y+radius+1),u:min(width,x+radius+1)]
            peak=np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma**2))
            np.maximum(centers_map[sl],peak,out=centers_map[sl])
            np.maximum(importance[sl],peak*min(1,9/max(1,d)),out=importance[sl])
        # Texture-rich background examples and random negative crops.
        dark=(128-ft[:,:,3].astype('i2'))*(target<.01)
        yy,xx=np.where((dark>42)&(cv2.dilate(target,np.ones((21,21),'u1'))<.01))
        samples=([points]*4+[tiny]*3+[weak]*3+[big]*2+[None]*4)
        if r['role']=='TJ':samples=samples*2
        for j,pool in enumerate(samples):
            if pool is None:
                if j%2 and len(xx):
                    idx=rand.randrange(len(xx));x,y=int(xx[idx]),int(yy[idx]);cat='hard'
                else:
                    x,y=rand.randrange(width),rand.randrange(height);cat='random'
            else:
                if not (pool or points):x,y=rand.randrange(width),rand.randrange(height);cat='random'
                else:
                    _,cx,cy,d,diff=rand.choice(pool or points)
                    cat='weak' if diff<=8 else 'small' if d<15 else 'other'
                    x,y=round(cx*sf),round(cy*sf)
            x=min(max(0,x-rand.randrange(21,75)),width-N)
            y=min(max(0,y-rand.randrange(21,75)),height-N)
            sl=np.s_[y:y+N,x:x+N]
            labels3=np.stack([np.minimum(1,target[sl]*1.5),centers_map[sl],importance[sl]],2)
            patches.append(np.concatenate([ft[sl],np.uint8(labels3*255)],2))
            rows.append([scale,cat])
        del ft,centers_map,target,importance
    np.save(path,np.stack(patches))
    return dict(key=key,role=r['role'],fold=r['fold'],weak=len(weak),large_weak=sum(p[3]>50 for p in weak),n=len(points),rows=rows)
if __name__=='__main__':
    BANK.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        items=[]
        for i,r in enumerate(pool.map(build,TRAIN),1):
            items.append(r)
            if i%40==0:print(i)
    for role in ['fit','TJ','cal']:
        sub=[v for v in items if v['role']==role]
        print(role,len(sub),sum(v['weak']>0 for v in sub),sum(v['weak'] for v in sub),sum(v['large_weak'] for v in sub))
    dump(D/'patches.json',dict(rows=items,code=sha(__file__),split=sha(H/'split.json')))

