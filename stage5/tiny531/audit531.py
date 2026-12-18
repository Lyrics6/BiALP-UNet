from summary531 import *
def audit():
    cfg=check531()
    fx.prior.init()
    train=get(ROOT/'train.json')
    rows=ordered45()
    assert len(set([q['sig']['image'] for q in train]+[r['sha256'] for r in rows]))==495
    assert set(cfg['dev']).isdisjoint({r['image_id'] for r in cases51()})
    ll=get(OUT/'lesions.json')
    rr=get(OUT/'photos.json')
    assert len(ll)==3410 and len(rr)==116
    assert len([r for r in ll if r['scale']=='tiny' and r['kind']=='EX'])==566
    for r in ll:
        for m in MODES:
            for k in METHODS:assert r['base']<=r[m+'_'+k]<=r['size']
    for r in rr:
        for m in MODES:
            for g in GRIDS:
                v=r[g][m]
                for k in METHODS:
                    assert v[k]['tp']==v['base']['tp']+v[k]['new_tp']
                    assert v[k]['fp']==v['base']['fp']+v[k]['new_fp']
    smoke=ROOT/'smoke'
    metadata=get(smoke/'summary.json')
    assert metadata['selection']==sha(OUT/'selection.json')
    photo=next(r for r in rows if r['sha256']==metadata['source'])
    diffs={}
    for g in GRIDS:
        a,t,y,labels,f,base=read531(photo,g)
        checks=[(k,t['idx'][z>cfg['cuts']['standard'][k]]) for k,z in responses531(t)]
        checks.append(('base',[]))
        for k,add in checks:
            pred=base.copy()
            pred.ravel()[add]=True
            with Image.open(smoke/(k+'_'+g+'.png')) as im:actual=np.asarray(im)>0
            diffs[g+'_'+k]=int(np.sum(actual^pred))
    result=dict(unique_file_hashes=495,training=len(train),development=len(cfg['dev']),evaluation=len(rr),
        original_regions=len(ll),tiny_ex=566,base_preserved=True,checked_entries=len(rr)*len(MODES)*len(GRIDS)*len(ALL531),
        single_image=photo['image_id'],pixel_differences=diffs,selection=sha(OUT/'selection.json'),summary=sha(OUT/'summary.json'),model=sha(NET/'net.pt'))
    print('pixel differences',diffs)
    save(ROOT/'verification.json',result)
    assert not any(diffs.values())
if __name__=='__main__':audit()
