"""Train fold-specific region classifiers on the 80 DDR calibration images only."""
from common64 import *
from sklearn.ensemble import ExtraTreesClassifier
import joblib
from combine import VOTES
Q=P/'maps'
RECORDS=get(P/'records.json')
def regions(m,area=8):
    n,z,st,_=cv2.connectedComponentsWithStats(m.astype('u1'),connectivity=8)
    for j in np.flatnonzero(st[1:,4]>=area)+1:
        x,y,w,h,k=map(int,st[j])
        if w*h>50000 or k>18000:continue
        rect=np.s_[max(y-6,0):y+h+6,max(x-6,0):x+w+6]
        yield rect,z[rect]==j
def descriptor(z,u,d,part):
    sl,m=part
    shell=(cv2.dilate(m.astype('u1'),np.ones((11,11),'u1'))>0)&~m
    y,x=np.where(m)
    size=len(y);w=x.max()-x.min()+1;h=y.max()-y.min()+1
    features=[np.log(size),size/(w*h),min(w,h)/max(w,h),np.sqrt(size)/(1+np.count_nonzero(m&~cv2.erode(m.astype('u1'),np.ones((3,3),'u1')).astype(bool)))]
    v=z[sl][m].astype('f')
    bg=z[sl][shell].astype('f')
    avg=v.mean(0)
    features.extend(np.r_[avg,v.std(0),avg-bg.mean(0) if len(bg) else avg*0])
    for a in [u,d]:
        inside=a[sl][m]
        features.extend([inside.mean(),inside.std(),inside.max(),inside.min(),a[sl][shell].mean() if shell.any() else 0])
    return features
def legacy_cal(k):
    old=np.load(Q/(k+'_old.npy')).astype('f')
    cut=[get(H/'scores'/a/'done.json')['thresholds']['ensemble']['cuts'][-1] for a in VOTES[3:]]
    return (old/np.array(cut,dtype='f')).mean(2)
def dataset(r):
    k=r['key'];x,y,w,h=r['box']
    z,ok,_=image16(r)
    sl=np.s_[y:y+h,x:x+w]
    z=z[sl];ok=ok[sl]>0
    full=np.load(CACHE/(k+'.npy'))[sl]
    target=full[:,:,11]>0
    neg=ok&~target
    d=legacy_cal(k)
    pred=np.load(Q/(k+'.npy'))
    groups=[]
    for f in range(6):
        p=pred[f-1] if f else np.rint(pred.mean(0)).astype('u1')
        hist=np.stack([np.bincount(p[:,:,i][neg],minlength=256) for i in range(5)])/ok.sum()
        u=p[:,:,0].astype('f')/255
        rows=[]
        for mask in [d>.82,d>1,u>.58,u>.76]:
            for part in regions(mask):
                rect,m=part
                hit=int(target[rect][m].sum())
                rows.append((descriptor(z,u,d,part),int(hit>=max(2,m.sum()*.05))))
        groups.append((hist,rows))
    return groups
def main():
    rows=[r for r in RECORDS if r['role']=='cal']
    assert len(rows)==80
    with ThreadPoolExecutor(3) as pool:
        parts=list(pool.map(dataset,rows))
    meta={}
    for f in range(6):
        hist=np.mean([v[f][0] for v in parts],axis=0)
        tail=hist[:,::-1].cumsum(1)[:,::-1]
        def threshold(level):
            return [int(np.where(np.r_[u,0]<=level)[0][0]) for u in tail]
        samples=[t for v in parts for t in v[f][1]]
        x,y=zip(*samples)
        clf=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=4,max_features=.55,random_state=6400,n_jobs=2)
        clf.fit(x,y);clf.n_jobs=1
        path=P/('classifier_'+str(f)+'.joblib')
        joblib.dump(clf,path,compress=2)
        meta[str(f)]=dict(high=threshold(.0008),mid=threshold(.003),low=threshold(.012),n=len(y),pos=sum(y),sha=sha(path))
        print(f,len(y),sum(y),threshold(.0008),threshold(.003),threshold(.012))
    dump(P/'classifiers.json',dict(meta=meta,cal=[r['key'] for r in rows],source=sha(__file__)))
if __name__=='__main__':main()

