"""A region classifier, B auxiliary type evidence, C constrained geodesic growth."""
from classify64 import *
from baseline64 import R
from functools import lru_cache
ARMS=['base','A','B','C','AB','AC','BC','ABC']
LEVELS={'recall':(.14,.21,.97,1.08),'mid':(.28,.35,1.,1.),'strict':(.46,.54,1.04,.94)}
@lru_cache(maxsize=6)
def get_clf(f):
    m=get(P/'classifiers.json')['meta'][str(f)]
    path=P/('classifier_'+str(f)+'.joblib')
    assert sha(path)==m['sha']
    return joblib.load(path),m
def inputs(r):
    k=r['key']
    x,y,w,h=r['box']
    if 'idx' in r:z=np.load(Q/(k+'_z.npy'))
    else:z=image16(r)[0][y:y+h,x:x+w]
    heat=np.load(Q/(k+'.npy'))[0]
    with np.load(R/(k+'.npz')) as a:
        return dict(z=z,p=heat,fold=r['fold'],**{name:a[name] for name in ('seed','wide','d','support','m')})
def geodesic(start,allowed,steps):
    cur=start.astype('u1')
    for i in range(steps):
        cur|=cv2.dilate(cur,None)&allowed
    return cur.astype(bool)
def refine(z,p,fold,seed,wide,d,support,m,levels=None):
    clf,meta=get_clf(fold)
    u=p[:,:,0].astype('f')/255
    strength=p.astype('f')/np.array(meta['high'],dtype='f')
    typed=strength[:,:,1:]
    # Dark/bright appearance and contrast relative to local normal background.
    contrast=z[:,:,4].astype('f')-128
    lab=z[:,:,10].astype('f')-128
    bg=z[:,:,13].astype('f')-128
    dark=(contrast<2)|(bg>5)|(lab>10)
    bright=(contrast>1)|(bg< -5)
    valid=p.max(2)>0
    edge=cv2.morphologyEx(z[:,:,1],cv2.MORPH_GRADIENT,np.ones((3,3),'u1'))
    type_ok=np.stack([dark,bright,bright,dark],2)
    # Core seeds for growth come from either previously accepted additions or
    # the immutable 5.6 mask, never from annotation.
    backbone=(support>.25)&(u>.47)
    items=list(regions(seed,1))
    new=[]
    for j in range(4):
        # More stringent control for isolated tiny red dots and exudates.
        t=[.92,.93,1.03,1.13][j]
        low=[.79,.75,.88,1.0][j]
        core=(typed[:,:,j]>=t)&(u>.54)&type_ok[:,:,j]
        area=(typed[:,:,j]>=low)&(u>.445)&valid
        for sl,b in regions(area,[16,12,7,5][j]):
            if (core[sl]&b).sum()<max(3,.06*b.sum()):continue
            if b.sum()>4000 or (b&~seed[sl]).sum()<3:continue
            new.append((sl,b,j))
    parts=items+[(sl,b) for sl,b,j in new]
    features=[descriptor(z,u,d,t) for t in parts]
    prob=clf.predict_proba(features)[:,1] if features else []
    records=[]
    old_parts=[]
    for (sl,b),score in zip(items,prob):
        prior=support[sl][b].mean()
        key=float(d[sl][b].mean())
        # Preserve large coherent three-branch responses and supported areas.
        protect=(prior>=.045 or (b.sum()>=420 and key>1.09))
        old_parts.append((sl,b,score,protect))
        records.append([int(b.sum()),round(float(score),4),int(protect),float(key),float(prior)])
    result={}
    for lvl in levels or LEVELS:
        cut,rescue,t,gain=LEVELS[lvl]
        approved=seed.copy()
        for sl,b,score,protected in old_parts:
            if not protected and score<cut:approved[sl][b]=False
        typed_raw=np.zeros_like(seed);typed_pass=np.zeros_like(seed)
        for (sl,b,j),score in zip(new,prob[len(items):]):
            a=typed[sl][:,:,j][b]
            if a.max()<[1.,1.,1.1,1.22][j]*t:continue
            if (a>=.92*t).sum()<.08*b.sum():continue
            if (type_ok[sl][:,:,j]&b).sum()<.44*b.sum():continue
            # Require stronger evidence for a proposal far from earlier responses.
            if not (wide[sl]&b).any() and u[sl][b].max()<.81*t:continue
            typed_raw[sl]|=b
            if score>=rescue:typed_pass[sl]|=b
        for a in [False,True]:
            for b in [False,True]:
                a0=approved if a else seed
                if b:a0=a0|(typed_pass if a else typed_raw)
                name=('A' if a else '')+('B' if b else '')
                result[lvl,name or 'base']=a0
                seeds=a0|backbone
                if not b:
                    ok=(strength[:,:,0]>=.73/gain)&(edge<46)&valid&((d>.5)|wide|(u>.74))
                    growth=geodesic(seeds,ok,3)&~seeds
                else:
                    growth=np.zeros_like(seed)
                    for j in range(4):
                        ok=(typed[:,:,j]>=([.68,.64,.83,.94][j]/gain))&type_ok[:,:,j]&valid
                        ok&=(edge<[39,46,50,33][j])&(u>[.42,.4,.45,.46][j])
                        src=seeds&(typed[:,:,j]>=[.72,.68,.85,.98][j])
                        growth|=geodesic(src,ok,[5,4,2,1][j])&~seeds
                if a:growth&=~(seed&~approved)
                result[lvl,name+'C']=a0|growth
    return result,records

