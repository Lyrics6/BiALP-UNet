"""Image-only proposal logic. All candidate maps share the 1024 long-edge grid."""
from core65 import *
MAPS=D/'scores'
AUD=D/'audit'
VAR=['S','H','I','HI','HID','HIE','HIDE','HIF','HIDEF']
def cached(r):
    k=r['key']
    x,y,w,h=r['box']
    prior=np.load(AUD/(k+'_prior.npy'))
    p=np.load(P/'maps'/(k+'.npy'))[0]
    if 'idx' in r:v=np.load(P/'maps'/(k+'_z.npy'),mmap_mode='r')
    else:v=image16(r)[0][y:y+h,x:x+w]
    with np.load(P/'base'/(k+'.npz')) as b:
        wide=b['wide'];old=b['d']
    return prior,p,v,wide,old
def context(prior,p,v,wide,old):
    dims=prior.shape[::-1]
    def up(q):return cv2.resize(q,dims)
    prior_prob=prior.astype('f')/255
    valid=up(cv2.erode(np.uint8(p.max(2)>0),np.ones((5,5),'u1')))>0
    distance=cv2.distanceTransform(np.uint8(prior<=16),cv2.DIST_L2,3)
    n=max(1,int(valid.sum()))
    frac=prior_prob.sum()/n
    legacy=up(p[:,:,0]).astype('f')/255
    potential=up(wide.astype('u1'))>0
    support=up(old)
    # Local contrast, high response on the multitask network and old candidates are supporting cues.
    cue=up(np.abs(v[:,:,4].astype('f')-128))
    bonus=np.clip((legacy-.45)*32,-10,12)+np.clip(cue/8,0,6)+potential*5
    bonus+=np.float32((distance>3)&(distance<48))*5
    return dict(fov=valid,distance=distance,allowed=valid&(prior<128),bonus=bonus,legacy=legacy,
        potential=potential,support=support,n=n,frac=float(frac),prior=prior_prob)
def heat(a,center=True):
    u=a[:,:,0].astype('f')
    if center:
        # The central heat contributes only near its peaks.
        c=a[:,:,1].astype('f')
        u=.47*u+.53*c+22
    return cv2.GaussianBlur(u,(3,3),.72)
def propose(h,cx):
    allowed=cx['allowed']
    d=cx['distance']
    q=h+cx['bonus']
    # Rank new local maxima outside accepted components and draw a small seed neighbourhood.
    win=(q>=cv2.dilate(q,np.ones((7,7),'u1')))&allowed&(d>1.3)&(h>=119)
    peaks=np.where(win,q,0).astype('f')
    local=cv2.dilate(peaks,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    rating=np.where((local>0)&allowed&(h>=102),.5*q+.5*local,0)
    return rating
def select(rating,cx,budget,minimum=143):
    # Budget relative to valid field, smaller on sparse predictions.
    density=np.clip(cx['frac']/.008,.12,1.)
    quota=max(1,round(cx['n']*budget*density))
    ids=np.flatnonzero(rating>=minimum)
    if len(ids)>quota:
        values=rating.ravel()[ids]
        ids=ids[np.argpartition(-values,quota-1)[:quota]]
    out=np.zeros_like(rating,dtype=bool);out.ravel()[ids]=True
    return out
def combine_maps(v):
    # Use both original scale and 1024 scale responses.
    h1=heat(v['HIDEF1024']);h2=heat(v['HIDEF0'])
    return .5*h1+.35*h2+.15*np.maximum(h1,h2)
def ablate(v,cx,dev):
    a={'base':np.zeros_like(cx['allowed'])}
    heats={k:heat(x,k[:-4] not in ('S','I')) for k,x in v.items() if k.endswith('1024')}
    if dev:
        heats.update(S512=heat(v['S512'],False),HIDEF512=heat(v['HIDEF512']),HI0=heat(v['HI0']))
    heats['HIDEF0']=heat(v['HIDEF0'])
    heats['blend']=combine_maps(v)
    for key,h in heats.items():
        a[key]=select(propose(h,cx),cx,.0015)
    return a
def maps(r):
    return {f.stem:np.load(f,mmap_mode='r') for f in (MAPS/r['key']).glob('*.npy') if '.tmp' not in f.name}

