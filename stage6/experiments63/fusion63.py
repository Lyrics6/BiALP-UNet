"""Candidate extraction on a 512 long-edge lattice. No annotations used here."""
from inputs63 import OUT,DATA,VAR
from combine import *
def keep(seed,region,area=45,cap=5000,fraction=.07):
    n,z,st,_=cv2.connectedComponentsWithStats(np.uint8(region),connectivity=8)
    count=st[:,4]
    core=np.bincount(z[seed],minlength=n)
    compact=count/np.maximum(1,st[:,2]*st[:,3])
    return ((np.arange(n)>0)&(count>=area)&(count<=cap)&(compact>=.17)&(core>=np.maximum(5,count*fraction)))[z]
def evidence(previous,box):
    l,t,w,h=box
    a=np.stack([s[t:t+h,l:l+w].astype('f')/max(1,cuts[-1]) for s,cuts in previous])
    # Confidence relative to each branch's calibrated high recall threshold.
    ddr=a[3:].min(0)
    rank=np.sort(a,axis=0)
    top,second,third,fourth=rank[-1],rank[-2],rank[-3],rank[-4]
    return ddr,top,second,third,fourth
def adapt(e,active):
    ddr,top,second,third,fourth=e
    strong=keep(ddr>=1.075,ddr>=1,65)
    if active=='strong':return strong
    # Lower threshold only when supported by several independent outputs.
    level={'strict':.94,'A':.89,'loose':.84}[active]
    seed=(second>=level)&(third>=level-.04)&(fourth>=level-.13)
    region=(third>=level-.09)&(second>=level-.06)
    return strong|keep(seed,region,55,3550,.10)
def addition(e,new,cuts,box,withA,mode='main'):
    x,y,w,h=box
    ddr,top,second,third,fourth=e
    q=new[y:y+h,x:x+w].astype('f')/max(cuts[-1],1)
    s={'strict':1.08,'main':1.,'open':.91}[mode]
    seed=(q>=s)&(second>=.74)
    region=(q>=s-.075)&(top>=.64)
    m=keep(seed,region,35,5400,.08)
    if withA:
        m|=adapt(e,'A')
    return m
def old_values(r):
    return [prediction_values(r,k) for k in VOTES]
def new_values(r,arm):
    folder=OUT/'scores'/arm
    label=str(r['fold']) if r['role']=='TJ' else 'ensemble'
    return np.load(folder/(r['key']+'.npy')),get(folder/'done.json')['cuts'][label]
def guard63(e,base,field,box,ns):
    x,y,w,h=box
    frac=base.sum()/float(field.sum())
    ddr,top,second,third,fourth=e
    # Require agreement across specialists when the earlier detector finds little.
    high=keep(ddr>=1.075,ddr>=1,65)
    consensus=np.median(np.stack(ns),0)
    independent=keep((second>=.83)&(consensus>=.95),(second>=.77)&(consensus>=.80),45,4200,.12)
    mid=keep((second>=.83)&(third>=.76)&(consensus>=.77),
             (second>=.73)&(third>=.66)&(consensus>=.65),45,4200,.09)
    output={}
    for name,m in [('safe',independent),('balanced',mid),('sensitive',mid|adapt(e,'loose'))]:
        candidate=m if frac>=.003 else np.zeros_like(m)
        if candidate.mean()>min(.032,max(.007,1.65*frac)):
            candidate=independent if independent.mean()<.018 else np.zeros_like(m)
        output[name]=high|candidate
    output['protected']=high|(adapt(e,'loose') if frac>=.003 else False)
    return output
def variants(r,partial=False,base=None,field=None):
    box=get(CACHE/(r['key']+'.json'))['box']
    e=evidence(old_values(r),box)
    out={'base':np.zeros(e[0].shape,bool)}
    for a in ['strong','strict','A','loose']:out[a]=adapt(e,a)
    if not partial:
        ns=[]
        for arm in VAR:
            s,cuts=new_values(r,arm)
            x,y,w,h=box
            if arm in ['D','BD','CD','BCD']:ns.append(s[y:y+h,x:x+w].astype('f')/max(cuts[-1],1))
            for on in (False,True):
                name=('A' if on else '')+('' if arm=='plain' else arm)
                for mode in ['main','strict','open']:
                    k=(name or 'ctrl')+('+' if arm=='plain' and on else '')+('_'+mode if mode!='main' else '')
                    out[k]=addition(e,s,cuts,box,on,mode)
        out.update(guard63(e,base,field,box,ns))
    return out

