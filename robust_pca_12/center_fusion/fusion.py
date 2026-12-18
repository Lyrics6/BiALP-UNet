"""Stage-one candidate generator. Input geometry, vessel descriptors and network outputs only."""
from anatomy import *
DEFAULT=dict(min_width=.04,min_shift_radius=.05,angle_degrees=30.)
def cos(u,v):
    return float(np.clip(u@v/max(np.linalg.norm(u)*np.linalg.norm(v),1e-9),-1,1))
def combine(d,aug,params,config=DEFAULT,mode='three'):
    o,p=np.array(d['points'])
    initial=dict(previous=p.tolist(),auto=p.tolist(),proposed=p.tolist(),od=o.tolist(),
                 status='retain',reason='stable',direct_arc=d['arc']['accepted'])
    if d['stage']['risk'][1]<.5:return initial
    R=d['radius']
    transform=np.array([d['side'],1.])*R
    current=(p-o)/transform
    disc,arc=anatomical(d,params)
    # Position prior learned from the original paired network, shrunk toward the camera-aware estimate.
    prior=(disc+np.array(MEAN))*.5
    # Two related mixed checkpoints form one family. The other model is a separate training recipe.
    q=(np.median(np.array(aug),axis=1)-p)/transform
    family=q[:2].mean(0)
    check=q[2]
    net=current+.5*(family+check)
    anatomy_step=disc-current
    vascular_step=arc-current
    support=[cos(family,anatomy_step),cos(family,vascular_step)]
    angle=float(np.cos(np.deg2rad(config['angle_degrees'])))
    conditions=dict(broad=bool(d['stage']['width'][1]>=config['min_width']),
        different=bool(np.linalg.norm(family)>=config['min_shift_radius']),
        family_consistent=cos(q[0],q[1])>=angle,second_model_consistent=cos(family,check)>=angle,
        nontrivial_second=bool(np.linalg.norm(check)>=.01))
    initial.update(conditions=conditions,disc_prior=(o+prior*transform).tolist(),vascular=(o+arc*transform).tolist(),
        neural=(o+net*transform).tolist(),directions=support,aux_cosine=cos(family,check),vessel_density=float(np.mean(d['density'])),
        reason='insufficient_agreement')
    if not all(conditions.values()):return initial
    # Do not overrule the primary network unless both structural cues support the neural displacement.
    compatible=min(support)>.5
    if compatible:
        weights=np.array([.35,.35,.30])
        reason='three_way_agreement'
    elif max(support)<-.5:
        # Expose a second hypothesis only, never write it to the automatic result.
        # Prefer the two-checkpoint family when a very sparse tree makes the geometry unreliable.
        if np.mean(d['density'])>=.03 or cos(family,check)<.95:
            return initial
        net=current+family
        weights=np.array([.8,.1,.1])
        reason='opposing_anatomy_sparse_vessels'
    elif cos(anatomy_step,vascular_step)>.5:
        weights=np.array([.2,.4,.4])
        reason='mixed_direction_structures_agree'
    else:return initial
    if mode=='network': weights=np.array([1.,0.,0.])
    elif mode=='network_od':
        weights[1]+=weights[2]
        weights[2]=0
    elif mode!='three':raise ValueError(mode)
    h=weights@np.array([net,prior,arc])
    guess=o+h*transform
    if not (.65<np.linalg.norm(h)<1.25 and h[0]>.55 and abs(h[1])<.4 and np.all(guess>=0) and np.all(guess<d['size'])):
        initial['reason']='out_of_range'
        return initial
    initial.update(proposed=guess.tolist(),neural=(o+net*transform).tolist(),weights=weights.tolist(),reason=reason,
                   status='automatic' if compatible else 'review_only')
    if compatible:initial['auto']=guess.tolist()
    return initial
def load_model():
    meta=get(OUT/'reference.json')
    assert meta['model']==sha(OUT/'anatomy.npz')
    with np.load(OUT/'anatomy.npz') as z:return dict(z)
def predict_all():
    params=load_model()
    rows={}
    saved=[]
    for r in info():
        name=r['sha']+'.json'
        d=get(OUT/'vessels'/name)
        assert np.array_equal(d['network'],r['points'])
        aug=get(OUT/'aug'/name) if d['stage']['risk'][1]>=.5 else None
        if aug is not None:
            assert r['sha'] not in get(OUT/'reference.json')['pseudo_targets']
        rec=combine(d,aug,params)
        rec['raw']=r['points'][1]
        rec['diameter']=2*d['radius']
        if rec['status']!='retain':
            rec['network_only']=combine(d,aug,params,mode='network')['proposed']
            rec['network_od']=combine(d,aug,params,mode='network_od')['proposed']
        rows[r['sha']]=rec
        if aug is not None:saved.append((r['sha'],d,aug))
    assert len(rows)==408
    lock(OUT/'predictions.json',dict(code=sha(Path(__file__)),reference=sha(OUT/'reference.json'),
         config=DEFAULT,rows=rows,scope='Development replay on known failures. No labels or photo IDs in decision rules.'))
    changes=[]
    for width in [.035,.04,.045]:
        for step in [.04,.05,.06]:
            for angle in [20.,30.,40.]:
                cfg=dict(min_width=width,min_shift_radius=step,angle_degrees=angle)
                decisions={k:combine(d,aug,params,cfg) for k,d,aug in saved}
                changes.append(dict(config=cfg,changed={k:v for k,v in decisions.items() if v['status']!='retain'}))
    lock(OUT/'stress_predictions.json',changes)
    print('All photos:',len(rows),'automatic:',sum(r['status']=='automatic' for r in rows.values()),'review only:',sum(r['status']=='review_only' for r in rows.values()))
if __name__=='__main__':predict_all()
