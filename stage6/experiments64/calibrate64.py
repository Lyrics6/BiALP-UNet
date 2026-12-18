"""Post-hoc component suggestions. Classification only. Never modifies binary masks."""
from common64 import *
from combine import mapping
from sklearn.ensemble import ExtraTreesClassifier
import joblib
from functools import lru_cache
Q=P/'maps'
def stats(z,n,fields):
    y,x=np.nonzero(z)
    index=z[y,x]
    size=np.bincount(index,minlength=n)
    iy=mapping(z.shape[0],fields.shape[0])[y]
    ix=mapping(z.shape[1],fields.shape[1])[x]
    v=fields[iy,ix].astype('f')
    mean=[];peak=[]
    for k in v.T:
        mean.append(np.bincount(index,weights=k,minlength=n)/np.maximum(1,size))
        high=np.zeros(n,'f')
        np.maximum.at(high,index,k)
        peak.append(high)
    return np.stack(mean+peak,axis=1)[1:]
def shape(st,long):
    area=st[1:,4]
    w,h=st[1:,2],st[1:,3]
    return np.stack([np.log1p(area*(960/long)**2),np.minimum(w,h)/np.maximum(w,h),area/(w*h)],1)
def train_one(r):
    k=r['key']
    x,y,w,h=r['box']
    z=image16(r)[0][y:y+h,x:x+w][:,:,[3,4,7,9,10]]
    ps=np.load(Q/(k+'.npy'))
    # Only calibration labels are used here, not held-out TJDR candidates.
    maps=np.concatenate([np.rint(ps.mean(0))[None].astype('u1'),ps],0)
    fields=np.concatenate([z,*list(maps)],2)
    packs=[]
    for j,lab in enumerate(labels(r)):
        n,m,st,_=cv2.connectedComponentsWithStats(np.uint8(lab),connectivity=8)
        if n<2:continue
        desc=stats(m,n,fields).reshape(n-1,2,7,5)
        packs.append((j,shape(st,max(m.shape)),desc))
    return packs
@lru_cache(maxsize=6)
def load(fold):
    path=P/('types_'+str(fold)+'.joblib')
    assert sha(path)==get(P/'type_fit.json')['hashes'][str(fold)]
    return joblib.load(path)
def calibrated(dest,seg,z,p,fold):
    n,m,st,_=cv2.connectedComponentsWithStats(np.uint8(seg),connectivity=8)
    index=np.zeros(n,'u1')
    rows=[]
    if n>1:
        fields=np.concatenate([z[:,:,[3,4,7,9,10]],p],2)
        x=np.hstack([shape(st,max(seg.shape)),stats(m,n,fields)])
        proba=load(fold).predict_proba(x)
        order=np.sort(proba,axis=1)
        index[1:]=np.where((order[:,-1]>=.45)&(order[:,-1]-order[:,-2]>.08),proba.argmax(1)+1,5)
        for j,vec in enumerate(proba,1):
            l,t,w,h,a=map(int,st[j])
            rows.append(dict(component=j,x=l,y=t,w=w,h=h,area=a,suggestion=(KINDS+['uncertain'])[index[j]-1],**{k:round(vec[i],4) for i,k in enumerate(KINDS)}))
    a=index[m]
    img=Image.fromarray(a).convert('P')
    img.putpalette([0,0,0,234,79,91,115,222,230,255,197,75,174,126,255,132,146,152]+[0]*750)
    img.save(dest/'types_calibrated.png')
    dump(dest/'regions_calibrated.json',rows)
    return a
if __name__=='__main__':
    rows=[r for r in get(P/'records.json') if r['role']=='cal']
    assert len(rows)==80
    with ThreadPoolExecutor(3) as pool:parts=[item for pack in pool.map(train_one,rows) for item in pack]
    hashes={}
    for fold in range(6):
        x=np.vstack([np.hstack([a,b[:,:,[0,fold+1],:].reshape(len(a),20)]) for j,a,b in parts])
        y=np.concatenate([np.full(len(a),j) for j,a,b in parts])
        clf=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=5,max_features=.65,random_state=647,n_jobs=3,class_weight='balanced')
        clf.fit(x,y);clf.n_jobs=1
        path=P/('types_'+str(fold)+'.joblib')
        joblib.dump(clf,path,compress=2)
        hashes[str(fold)]=sha(path)
        print(fold,np.bincount(y))
    dump(P/'type_fit.json',dict(hashes=hashes,samples=np.bincount(y).tolist(),code=sha(__file__)))

