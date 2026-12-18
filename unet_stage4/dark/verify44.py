"""Consistency and split checks, including replay from an original photograph."""
from score44 import *
def verify44():
    train,test=sets44()
    assert len({r['image_id'] for r in train+test})==495
    cfg=get(R44/'selection.json')
    assert cfg['dev']==[r['image_id'] for r in test if r['role']=='lesion_dev']
    assert get(MODEL44/'history.json')[-1]['step']==STEPS44
    assert cfg['model']==sha(MODEL44/'net.pt') and cfg['code']==sha(D44/'score44.py')
    assert get(MODEL44/'recipe.json')['training']==sha(D44/'train_manifest.json')
    assert [r['source'] for r in get(D44/'train_manifest.json')]==[r['sha256'] for r in train]
    assert [r['source'] for r in get(D44/'eval_manifest.json')]==[r['sha256'] for r in test]
    for m,budget in BUDGETS.items():
        for s in cfg['performance'][m].values():assert s['extra_fpr']<=budget
    records=get(R44/'per_photo.json')
    summary=get(R44/'summary.json')
    old={r['id']:r for r in get(RESULT/'per_photo.json')}
    for r,case in zip(records,test,strict=True):
        assert r['id']==case['image_id'] and r['role']==case['role']
        d=D44/'cache'/r['id']
        assert get(d/'pred.json')['dense']==sha(d/'pred.npy')
        for mode in MODES44:
            base=r[mode]['base']
            assert base==old[r['id']]['calibrated']['ABC']
            for k,v in r[mode].items():
                assert v['tp']+v['fn']==r['annotated'] and v['tp']+v['fp']<=r['pixels']
                assert v['tp']>=base['tp'] and v['fp']>=base['fp']
                if r['annotated']:assert v['dice']==2*v['tp']/(2*v['tp']+v['fn']+v['fp'])
    for mode in MODES44:
        for role in ROLES44:assert summary[mode][role]==summarize44([r for r in records if r['role']==role],mode)
    with (R44/'per_photo.csv').open(encoding='utf-8-sig') as f:items=list(csv.DictReader(f))
    assert len(items)==196*5*4==len({(r['id'],r['mode'],r['arm']) for r in items})
    tiny=get(R44/'micro.json')
    assert tiny['both']['n']==854 and tiny['fresh']['n']==494 and tiny['lesion_confirm']['n']==360
    assert tiny['both']['matched']['support']['any_hit']==get(R44/'support.json')['summary']['hits']
    for mode in MODES44:
        for k,s in tiny['both'][mode].items():
            assert 0<=s['covered25']<=s['any_hit']<=854
            for m,v in s.items():assert v==sum(tiny[g][mode][k][m] for g in ['fresh','lesion_confirm'])
    regions=get(R44/'regions.json')
    assert len(regions['rows'])==116 and regions['primary']==cfg['primary']
    smoke=D44/'smoke'
    meta=get(smoke/'summary.json')
    assert meta['archive']==sha(smoke/'outputs.npz') and meta['selection']==sha(R44/'selection.json')
    r,=[r for r in test if r['sha256']==meta['source']]
    rid=r['image_id']
    err={}
    with np.load(smoke/'outputs.npz') as z,np.load(D44/'cache'/rid/'field.npz') as v,np.load(T/'maps'/rid/'late.npz') as old:
        f=z['fov']
        assert np.array_equal(f,field44(rid)['fov'])
        err['ABC']=float(np.max(abs(z['ABC']-old['ABC'])))
        assert np.array_equal(z['base'][f],old['ABC']>.675)
        for k in ARMS44:
            err[k]=float(np.max(abs(z[k]-v[k])))
            for mode in MODES44:
                mask=z[mode+'_'+k]
                assert np.array_equal(mask[f],(old['ABC']>.675)|(v[k]>cfg['cuts'][mode][k])) and not mask[~f].any()
                if mode=='matched':
                    with Image.open(smoke/(mode+'_'+k+'_mask.png')) as im:assert np.array_equal(np.asarray(im)>0,mask)
        assert max(err.values())<1e-5,err
    with Image.open(smoke/'native_mask.png') as im,Image.open(r['image_path']) as src:
        assert im.size==src.size
        mask=np.asarray(im)>0
    with Image.open(smoke/'native_added.png') as im:
        extra=np.asarray(im)>0
        assert not (extra&~mask).any()
    report=dict(training=len(train),tested=len(test),exact_file_overlap=0,dev=80,rows=len(items),baseline_matches=len(records),
        micro=tiny['both']['n'],model=cfg['model'],summary=sha(R44/'summary.json'),smoke=rid,max_errors=err,matched_masks=16)
    save(D44/'verification.json',report)
    print(report)
if __name__=='__main__':verify44()
