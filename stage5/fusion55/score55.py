"""Reconstruct the exact 5.4 limit baseline and generate sparse independent evidence."""
from infer55 import *
from itertools import combinations
ROUTES='HML'
SETS=['base']+[''.join(a) for j in range(1,4) for a in combinations(ROUTES,j)]
BRANCHES=[s+v for s in ROUTES for v in ['0','1']]
MODES55=['balanced','strict','recall']
def design55():
    check54()
    prior=get(RES54/'limit_selection.json')
    assert prior['code']==sha(D54/'limit54.py')
    policy=dict(baseline='5.4 limit',prior=sha(RES54/'limit_selection.json'),train=sha(D55/'train.json'),data=sha(D55/'patch55.py'),
        fit=sha(D55/'fit55.py'),infer=sha(D55/'infer55.py'),signals=sha(__file__),native=sha(ROOT/'data531.py'),
        arms=SETS,budget={'H':.00040,'M':.00012,'L':.00018},total=.00055,
        review=dict(max_normal_added=.00025,max_components_added=8,max_group_dice_drop=.002),
        procedure='Selection uses the 80 development images and both grids. For each branch compare raw and confirmed ranks. Balanced chooses a threshold within 0.0004 Dice of the best budget-feasible score, maximizing class-specific previously missed coverage. Strict maximizes Dice with 1/3 budget. Recall uses the balanced rank with full branch budget. Evaluate all eight masks. Rank balanced and strict combinations by mean Dice with no grid regression, and mean added FPR no more than total on either grid. Use the simplest eligible combination within 0.0002 of best, then higher mean Dice. Report recall separately. Release checks on previously reviewed groups: no more than .002 Dice loss in either DDR subgroup, nonnegative average aligned Dice gain, <=.025 percentage points mean extra normal area and <=8 extra components per normal image. If a candidate fails, follow development ranking until a candidate passes. Never remove limit pixels.')
    lock(D55/'design.json',policy)
    return policy
def baseline55(r):
    rid=r['image_id']
    a=field44(rid)
    shape=np.load(C52/rid/'ed.npy',mmap_mode='r').shape
    f=raw_fov45(a,shape[::-1])
    ix,m=read54(r,'native')
    cap=get(RES54/'limit_selection.json')['selection']['cap']
    level=choose_limit54(sizes54(m,int(f.sum())),cap)
    key=LEVELS[level]
    n=np.zeros_like(f);n.ravel()[ix[m[key]]]=True
    ix,m=read54(r,'aligned')
    ac=np.zeros_like(a['fov']);ac.ravel()[ix[m[key]]]=True
    return a,shape[::-1],dict(native=f,aligned=a['fov']),dict(native=n,aligned=ac),level
def geodesic55(base,light,border,scale):
    # Min along a path, max over paths. At every threshold the added pixels are
    # connected to a bright core by steps that all meet that threshold.
    seed=base&((light>.24)|(border>.30))
    allowed=np.where(base,0.,.69*light+.31*border).astype('f')
    out=seed.astype('f')
    for _ in range(max(1,round(3*scale))):
        out=np.maximum(out,np.minimum(cv2.dilate(out,np.ones((3,3),np.uint8)),allowed))
    out[base]=0
    return out
def compute55(a,shape,g,f,base,ed,ctx,micro):
    def plane(z):
        if z is None:return np.zeros_like(f,dtype='f')
        u=z.astype('f')/65535
        if g=='native':
            return u if u.shape==f.shape else cv2.resize(u,shape,interpolation=cv2.INTER_LINEAR)
        out=np.zeros_like(f,dtype='f')
        out[f]=map_to_field(u,(u.shape[1],u.shape[0],0,0),shape,a['matrix'],f)
        return out
    scale=max(shape)/960 if g=='native' else 1.
    he,light,border=[plane(q) for q in ctx] if ctx is not None else [plane(None) for _ in range(3)]
    light[~f]=0
    border[~f]=0
    ma=plane(micro[0] if micro is not None else None)
    l=geodesic55(base,light,border,scale)
    # Support from the ED rank. Its absence is a soft discount for dark candidates.
    li=geodesic55(base,light,np.clip(.35*border+.65*light,0,1),scale)
    idx=np.flatnonzero(f&~base&((he>.099)|(ma>.099)|(l>.099)|(li>.099))).astype('i')
    s=ed.ravel()[idx].astype('f')
    ed_weight=1/(1+np.exp(np.clip((350-s)/230,-20,20)))
    def extract(z):return z.ravel()[idx]
    h,m,t=map(extract,[he,ma,l])
    z=np.stack([h,h*(.52+.48*ed_weight),m,m*(.58+.42*ed_weight),t,extract(li)],axis=0)
    assert np.isfinite(z).all()
    return dict(idx=idx,base=np.flatnonzero(base).astype('i'),z=np.rint(z*1000).astype('i2'))
def score55(r):
    rid=r['image_id']
    d=C55/rid
    wait=time.monotonic()
    while not (d/'micro.json').exists():
        if time.monotonic()-wait>900:raise TimeoutError(rid)
        time.sleep(1)
    sig=dict(photo=r['sha256'],design=sha(D55/'design.json'),prior=sha(CACHE54/rid/'ready.json'))
    maps={}
    for name in NETWORKS55:
        stamp=d/(name+'.json')
        record=get(stamp)
        assert record['sig']['source']==r['sha256'] and record['sig']['weights']==sha(N55/name/'net.pt')
        assert record['sig']['code']==sha(D55/'infer55.py') and record['digest']==sha(d/(name+'.npy'))
        sig[name]=sha(stamp)
        maps[name]=np.load(d/(name+'.npy'),mmap_mode='r')
    ready=d/'ready.json'
    if ready.exists():
        assert get(ready)['sig']==sig
        return
    a,shape,fields,bases,level=baseline55(r)
    rec=dict(sig=sig,level=level)
    for g in GRIDS:
        t=compute55(a,shape,g,fields[g],bases[g],ed54(rid,a,g),maps['context'],maps['micro'])
        dst=d/(g+'.npz')
        np.savez(dst,**t)
        rec[g]=sha(dst)
    save(ready,rec)
if __name__=='__main__':
    design55()
    rows=ordered45()
    assert [r['image_id'] for r in rows[:80]]==get(D54/'design.json')['dev']
    start=time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        for i,_ in enumerate(pool.map(score55,rows),1):
            if i%20==0 or i==1:print(i,round(time.monotonic()-start,1))
    print('done')
