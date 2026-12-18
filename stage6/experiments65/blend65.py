"""Fusion and incremental false-area budgets. No annotation input."""
from propose65 import *
PLANS={
 'careful':(.00055,161,.00016),
 'balanced':(.00145,155,.00032),
 'sensitive':(.0029,151,.00055),
 'wide':(.005,147,.0009)}
def smart(v,cx):
    # Re-weight responses towards genuine peaks in the original-scale center map.
    orig=heat(v['HIDEF0']);med=heat(v['HIDEF1024'])
    center=cv2.GaussianBlur(v['HIDEF0'][:,:,1].astype('f'),(3,3),.72)
    prominence=np.clip(center-cv2.blur(center,(19,19)),0,70)
    contrast=.62*orig+.38*med
    prior=heat(v['HI1024'])
    joint=.80*contrast+.20*prior+.23*prominence-5
    # Score peaks rather than every pixel in a diffuse response.
    q=joint+.62*cx['bonus']
    best=(q>=cv2.dilate(q,np.ones((5,5),'u1')))&cx['allowed']&(cx['distance']>1.8)&(joint>=116)
    peaks=np.where(best,q,0).astype('f')
    close=cv2.dilate(peaks,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    far=cv2.dilate(peaks,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    # Keep a compact core, then let high contrast regions extend a short distance.
    rate=np.where(close>0,.8*close+.2*q,0)
    rate=np.maximum(rate,np.where((far>0)&(orig>156)&(q>=far-13),.40*far+.60*q-9,0))
    rate[~cx['allowed']]=0
    return rate,joint,orig
def broad(v,cx,joint):
    # Reconsider rejected large components with independent, local network support.
    region=cx['potential']&cx['allowed']
    n,z,st,_=cv2.connectedComponentsWithStats(region.astype('u1'),connectivity=8)
    sel=np.zeros_like(region)
    opts=[]
    for j in range(1,n):
        x,y,w,h,area=map(int,st[j])
        if not 125<=area<=6000 or area/(w*h)<.27 or min(w,h)<10:continue
        sl=np.s_[y:y+h,x:x+w]
        m=z[sl]==j
        pr=cx['legacy'][sl][m]
        a=joint[sl][m]
        score=float(a.mean()+pr.mean()*42)
        if a.max()<136 or score<137 or pr.max()<.53:continue
        opts.append((score,j))
    if opts:
        top=max(opts)[1]
        sel=(z==top)&(joint>94)
    return sel
def pick(rate,cx,limit,minimum,sparse):
    # Nominal cap on small additions, before optional large-region rescue.
    f=float(np.clip((cx['frac']-.002)/.012,0,1))
    budget=round(cx['n']*(sparse+(limit-sparse)*f))
    ids=np.flatnonzero(rate>=minimum+5*(1-f))
    if len(ids)>budget:ids=ids[np.argpartition(-rate.ravel()[ids],max(0,budget-1))[:budget]]
    out=np.zeros_like(rate,dtype=bool);out.ravel()[ids]=True
    return out
def options(v,cx):
    rate,joint,orig=smart(v,cx)
    large=broad(v,cx,joint)
    result={'base':np.zeros_like(large),'large':large}
    for name,params in PLANS.items():
        a=pick(rate,cx,*params)
        result[name]=a
        result[name+'_L']=a|large
    return result

