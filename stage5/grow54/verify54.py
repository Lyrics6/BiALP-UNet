"""Independent dense reference check and original-coordinate component merger audit."""
from eval54 import *
def verify54():
    plan,k=check54()
    assert k=='bright'
    fx.prior.init()
    rr=get(RES54/'photos.json')
    ll=get(RES54/'lesions.json')
    photos={r['image_id']:r for r in cases51()}
    assert set(photos).isdisjoint(plan_id for plan_id in get(D54/'design.json')['dev'])
    assert len(photos)==len(rr)==116 and len(ll)==3410
    for q in ll:
        for key in rr[0]['native']:assert q[baseline54(key)]<=q[key]<=q['size']
    assert sum(q['kind']=='EX' and q['scale']=='tiny' for q in ll)==566
    # Check row boundaries, diagonal connections and isolated weak components.
    rng=np.random.default_rng(5412)
    for _ in range(50):
        shape=(37,59)
        weak=rng.random(shape)<rng.uniform(.01,.75)
        seed=rng.random(shape)<.015
        idx=np.flatnonzero((weak|seed).ravel())
        z=Lattice(idx,shape).grow(seed.ravel()[idx],weak.ravel()[idx])
        count,lab=cv2.connectedComponents(np.uint8(weak|seed),connectivity=8)
        valid=np.zeros(count,bool);valid[lab[seed]]=True
        assert np.array_equal(z,valid[lab].ravel()[idx])
    def one(record):
        rid=record['id']
        n=dict(id=rid,normal=record['role']=='round_holdout')
        for g in GRIDS:
            idx,masks=read54(photos[rid],g)
            shape=field44(rid)['fov'].shape if g=='aligned' else np.load(C52/rid/'ed.npy',mmap_mode='r').shape
            fp=CACHE/rid/(g+'.npz')
            with np.load(fp) as z:
                seed=np.zeros(shape,bool);seed.ravel()[z['base']]=True
                low=seed.copy()
                low.ravel()[z['idx'][np.rint(z['x'][:,0].astype('f')*1000)>904]]=True
            count,lab=cv2.connectedComponents(np.uint8(low),connectivity=8)
            allowed=np.zeros(count,bool);allowed[lab[seed]]=True
            ac=np.zeros(shape,bool);ac.ravel()[idx[masks['AC']]]=1
            expected=ac|allowed[lab]
            act=np.zeros(shape,bool);act.ravel()[idx[masks['bright1']]]=1
            assert np.array_equal(act,expected) and not (ac&~act).any()
            if g=='native' and n['normal']:
                n0,l0=cv2.connectedComponents(np.uint8(ac))
                n1,l1=cv2.connectedComponents(np.uint8(act))
                assert n0-1==record[g]['AC']['components'] and n1-1==record[g][k]['components']
                touched=np.unique(l1[ac])
                assert len(touched)==n1-1
                n.update(before=n0-1,after=n1-1,reduction=n0-n1,added=int((act&~ac).sum()))
        return n
    with ThreadPoolExecutor(2) as pool:normal=[r for r in pool.map(one,rr) if r['normal']]
    write54('normal_mergers.csv',normal)
    smoke=D54/'smoke'
    meta=get(smoke/'summary.json')
    photo=next(r for r in photos.values() if r['sha256']==meta['source'])
    diff={}
    for g in GRIDS:
        a=field44(photo['image_id'])
        shape=a['fov'].shape if g=='aligned' else rgb531(photo['image_path']).shape[:2]
        idx,arms=extended54(photo,g,shape,plan)
        for method in list(meta[g])+['selected']:
            predicted=np.asarray(Image.open(smoke/(method+'_'+g+'.png')))>0
            expected=np.zeros(shape,bool)
            expected.ravel()[idx[arms[k if method=='selected' else method]]]=True
            diff[g+'_'+method]=int((predicted^expected).sum())
    print('masked differences',sum(diff.values()),len(diff))
    assert not any(diff.values())
    info=dict(baseline='AC',control=['C','BC'],dev=80,review=len(rr),original_components=len(ll),
        dense_reference_grids=2*len(rr),random_lattice_tests=50,primary=k,baseline_preserved=True,
        original_normal_regions=sum(r['before'] for r in normal),final_normal_regions=sum(r['after'] for r in normal),
        merged_reduction=sum(r['reduction'] for r in normal),mergers_on_images=sum(r['reduction']>0 for r in normal),
        smoke=photo['image_id'],different_pixels=diff,summary=sha(RES54/'summary.json'),selection=sha(RES54/'seed_choice.json'))
    save(D54/'verification.json',info)
    print(info['merged_reduction'],info['mergers_on_images'])
if __name__=='__main__':verify54()
