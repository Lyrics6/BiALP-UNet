"""Additional fusion tests. Compact peak seeds and multi-network consensus for weak regions."""
from blend65 import *
from measure65 import evaluate,report
def candidates(v,cx):
    rate,joint,orig=smart(v,cx)
    large=broad(v,cx,joint)
    seg=v['HIDEF1024'][:,:,0].astype('f')
    native=v['HIDEF0'][:,:,0].astype('f')
    hi=v['HI1024'][:,:,0].astype('f')
    # Recover coherent regions in which networks support neighboring pixels,
    # not just high isolated maxima.
    area=.43*seg+.34*native+.23*hi
    strength=.6*area+.4*joint+np.clip(cx['legacy']*25-10,-7,8)
    f=cx['frac'];n=cx['n']
    def restore(cut):
        loose=(strength>=cut-22)&cx['fov']&(seg>=120)&(native>=110)
        hot=(strength>=cut)&(orig>=143)&(cx['legacy']>.4)
        nreg,z,st,_=cv2.connectedComponentsWithStats(np.uint8(loose),connectivity=8)
        sizes=st[:,4]
        high=np.bincount(z[hot],minlength=nreg)
        support=np.bincount(z.ravel(),weights=cx['prior'].ravel(),minlength=nreg)
        ok=(sizes>=60)&(sizes<=3600)&(st[:,2]>6)&(st[:,3]>6)&(sizes>.22*st[:,2]*st[:,3])
        ok&=(high>=np.maximum(12,sizes*.13))
        ok&=(support>=sizes*.03)|(high>=sizes*.22)
        ok[0]=False
        mask=ok[z]&cx['allowed']
        if mask.sum()>max(.003*n,min(.008*n,n*f*.35)):
            mask&=(strength>=cut-6)
        if mask.sum()>.008*n:mask[:]=False
        return mask
    out={}
    # Give near-neighbour peaks priority when old and new networks agree.
    alt=.72*orig+.28*heat(v['HI1024'])+.55*cx['bonus']
    near=(cx['distance']<32)&(cx['distance']>1.5)
    alt+=np.where(near,6.,0.)
    smallscore=alt-cv2.blur(alt,(17,17))
    alt+=np.clip(.27*smallscore,-8,16)
    peaks=(alt>=cv2.dilate(alt,np.ones((5,5),'u1')))&cx['allowed']&(cx['distance']>1.4)&(orig>110)
    seed=np.where(peaks,alt,0).astype('f')
    tight=cv2.dilate(seed,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    mult=np.where((tight>0)&cx['allowed'],.67*tight+.33*alt,0)
    sparse=np.maximum(rate,mult)
    # Protect normal photos with weaker evidence and cap growth relative to prior.
    high=restore(178);med=restore(170);low=restore(164)
    out['high']=high;out['med']=med;out['low']=low
    for name,limit,cut,tiny in [('tight',.00135,161,.00012),('regular',.0028,155,.00025),('relaxed',.005,147,.00037),('search',.009,142,.00048)]:
        q=pick(sparse,cx,limit,cut,tiny)
        out[name]=q
        for suffix,mask in [('H',high),('M',med),('L',low)]:
            out[name+suffix]=q|mask|large
    return out
def case(r):
    k=r['key']
    limit=time.monotonic()+720
    while not (MAPS/k/'HIDEF0.npy').exists():
        if time.monotonic()>limit:raise TimeoutError(k)
        time.sleep(1)
    cx=context(*cached(r))
    return evaluate(r,candidates(maps(r),cx))
if __name__=='__main__':
    rows=[];rec=[]
    with ThreadPoolExecutor(2) as pool:
        for i,(a,b) in enumerate(pool.map(case,TEST65),1):
            rows+=a;rec+=b
            if i%30==0:print(i)
            if i==60:report(D/'adaptive_dev',rows,rec)
    report(D/'adaptive',rows,rec)

