"""Frozen 5.3 V plus four independent signals, in aligned and native coordinates."""
from predict531 import *
from itertools import combinations
SWITCH=[''.join(c) for n in range(1,5) for c in combinations('ABCD',n)]
METHODS=['flat']+SWITCH
ALL531=['base']+METHODS
def design531():
    check53()
    v=get(R53/'verifier_selection.json')
    assert v['cuts']['standard']['V']==947 and v['verifier']==sha(V53/'done.json')
    rules=dict(model=sha(NET/'net.pt'),input=sha(ROOT/'predict531.py'),code=sha(__file__),
        baseline=sha(R53/'verifier_selection.json'),validation='80 dev photos with 5.3 held-out scores. Thresholds locked before 116-photo evaluation.',
        budget=.00030,strict=.00010,methods=METHODS,
        rule='Add to 5.3 V only. Compare 15 nonempty subsets and a uniform threshold reference. Same mean incremental negative pixel budget on each grid. Choose the standard arm with most native EX tiny covered25 then hits then mean Dice among those with no average Dice decline and within .005 of best eligible Dice. Keep base if none. Strict budget for sensitivity.')
    lock(ROOT/'design.json',rules)
    return rules
def map531(a,tiny,g):
    if g=='native':return tiny.astype('f')/65535
    h,w=tiny.shape
    z=np.zeros(a['fov'].shape,'f')
    z[a['fov']]=map_to_field(tiny.astype('f')/65535,(w,h,0,0),(w,h),a['matrix'],a['fov'])
    return z
def signals531(base52,ix,mat,prob,tiny,field,g):
    # Input columns exactly as in desc53: A-D, colour, location, raw, G/L/U/D/E.
    base=base52.copy()
    base.ravel()[ix[prob>947]]=True
    shape=base.shape
    scale=max(shape)/960 if g=='native' else 1.
    valid=(prob>=80)|(tiny.ravel()[ix]>.19)
    idx=ix[valid]
    x=mat[valid].astype('f')
    v=prob[valid].astype('f')/1000
    light,neural,glare=x[:,0],x[:,1],x[:,2]
    vessel=np.maximum(x[:,16],x[:,17])/255
    safe=np.clip(glare,0,1)*(1-.35*vessel)
    detail=np.clip((x[:,4]+1)/13,0,1)
    # A. Size and shape of a weak island, pre-fill contrast and old bright score.
    canvas=np.zeros(shape,np.uint8)
    canvas.ravel()[idx]=np.uint8(v>=.28)
    n,ids,st,_=cv2.connectedComponentsWithStats(canvas)
    labels=ids.ravel()[idx]
    diam=2*np.sqrt(st[:,4]/np.pi)/scale
    fill=st[:,4]/np.maximum(1.,st[:,2].astype(float)*st[:,3])
    compact=(np.clip((7-diam)/4,0,1)*np.clip(fill*1.8,0,1))[labels]
    A=(.25+.75*compact)*(.20+.3*neural+.3*detail+.2*np.clip(light*3,0,1))*safe
    del ids,labels
    # B. Independent local maxima in a neighbourhood, with central peak excluded.
    canvas=np.zeros(shape,'f')
    canvas.ravel()[idx]=np.where((v>.32)&(light>.075),(.55*v+.25*neural+.2*detail)*safe,0)
    def kernel(rad):return max(1,round(scale*rad))*2+1
    k=kernel(2.5)
    peaks=np.uint8((canvas>.36)&(canvas==cv2.dilate(canvas,np.ones((k,k),np.uint8))))
    _,_,_,centers=cv2.connectedComponentsWithStats(peaks)
    peaks.fill(0)
    yy,xx=np.rint(centers[1:,::-1]).astype(int).T
    peaks[yy,xx]=1
    def count(rad):
        n=kernel(rad)
        return cv2.boxFilter(peaks,cv2.CV_32F,(n,n),normalize=False,borderType=cv2.BORDER_CONSTANT).ravel()[idx]
    local=count(3)
    density=.6*np.clip((count(12)-local)/2,0,1)+.4*np.clip((count(20)-local)/4,0,1)
    B=density*(.45+.30*neural+.25*detail)*safe
    # D. Local signed PCA detail relative to two background scales, discounted when unreliable.
    L=x[:,27:35]
    delta=L[:,1]*20-.5*L[:,3]*18-.5*L[:,4]*16
    reliable=L[:,7]/(1+np.abs(L[:,3]*18-L[:,4]*16)/12)
    D=2*(np.clip(delta/15,-.5,1)*.65+.35*np.clip((L[:,1]*20-2)/18,-.5,1))*reliable*safe
    # Allow the specialist to seed pixels outside the old candidate list.
    other=(tiny>=.37)&field&~base
    other.ravel()[idx]=False
    new=np.flatnonzero(other)
    use=~base.ravel()[idx]
    indexes=np.concatenate([idx[use],new]).astype('i')
    first=np.stack([v,A,B,D],1)[use]
    extra=np.zeros((len(new),4),'f')
    signals=np.column_stack([np.vstack([first,extra]),tiny.ravel()[indexes]]).astype('float16')
    assert np.isfinite(signals).all() and not base.ravel()[indexes].any()
    return dict(base=np.flatnonzero(base).astype('i'),idx=indexes,x=signals)
def responses531(t):
    v,a,b,d,c=t['x'].astype('f').T
    # Log-odds rank only. These numbers are not calibrated probabilities.
    logit=lambda x:np.log((x+.002)/(1.002-x))
    orig=logit(v)
    specialist=np.maximum(orig+.98*(c-.35)*3,logit(c)+.55+1.3*v)
    for k in METHODS:
        s=specialist.copy() if 'C' in k else orig.copy()
        if 'A' in k:s+=2.4*a
        if 'B' in k:s+=2.35*b
        if 'D' in k:s+=d
        if 'C' not in k:s[v==0]=-10
        yield k,np.clip(np.rint(300+50*s),0,1000).astype('int16')
def build531(r):
    rid=r['image_id']
    d=CACHE/rid
    start=time.monotonic()
    while not (d/'tiny.json').exists():
        if time.monotonic()-start>600:raise TimeoutError(rid)
        time.sleep(1)
    src=C53/rid
    m=get(d/'tiny.json')
    assert m['sig']['image']==r['sha256'] and m['data']==sha(d/'tiny.npy')
    assert m['sig']['code']==sha(ROOT/'predict531.py') and m['sig']['model']==sha(NET/'net.pt')
    verified=get(src/'verified.json')
    assert verified['model']==sha(V53/'done.json') and verified['data']==sha(src/'details.json')
    sig=dict(network=sha(d/'tiny.json'),design=sha(ROOT/'design.json'),prior=sha(src/'verified.json'))
    dest=d/'signals.json'
    if dest.exists():
        assert get(dest)['sig']==sig
        return
    a=field44(rid)
    tiny=np.load(d/'tiny.npy')
    rec=dict(sig=sig)
    for g in GRIDS:
        f=a['fov'] if g=='aligned' else raw_fov45(a,tiny.shape[::-1])
        path=src/(g+'_detail.npz')
        assert sha(path)==get(src/'details.json')[g]
        with np.load(path) as z:ix,mat=z['idx'],z['x']
        assert verified[g]==sha(src/(g+'_check.npy'))
        prob=np.load(src/(g+'_check.npy'))
        base=np.zeros_like(f)
        with np.load(src/(g+'.npz')) as z:base.ravel()[z['base']]=True
        t=signals531(base,ix,mat,prob,map531(a,tiny,g),f,g)
        assert f.ravel()[t['idx']].all()
        destg=d/(g+'.npz')
        np.savez(destg,**t)
        rec[g]=sha(destg)
    save(dest,rec)
if __name__=='__main__':
    design531()
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(build531,ordered45()),1):
            if i%20==0 or i==1:print(i,round(time.monotonic()-start,1))
    print('done')
