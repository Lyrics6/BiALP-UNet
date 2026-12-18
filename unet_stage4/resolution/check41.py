"""Audit the matched comparisons and single-image replay."""
from metrics41 import *
def audit():
    plan()
    cfg=get(RESULT/'selection.json')
    assert cfg['scoring']==sha(HERE/'metrics41.py')
    rows=get(RESULT/'per_photo.json')
    native=get(HERE/'native/per_photo.json')
    reference=get(A/'single_pca/per_photo.json')
    earlier=get(HERE/'first2/per_photo.json')
    test=fx.old.cohorts()
    train=get(H/'fit_all.json')['rows']
    assert len(train)==299 and len(test)==len(rows)==196 and len(native)==84
    assert len({r['sha256'] for r in train+test})==495
    assert {r['image_id'] for r in test if r['role']=='lesion_dev'}==set(cfg['dev']) and len(cfg['dev'])==80
    assert {r['id'] for r in native}=={r['image_id'] for r in test if r['role'] in ['fresh','lesion_confirm']}
    for side in SIDES:
        recipe=get(weights(side)/'recipe.json')
        assert recipe['steps']==get(weights(side)/'history.json')[-1]['step']==1600
        assert recipe['ids']==[r['image_id'] for r in train]
        if side!=960:assert recipe['features']==sha(HERE/'train'/str(side)/'manifest.json')
    parity=[]
    for src,r,old,early in zip(test,rows,reference,earlier,strict=True):
        assert src['image_id']==r['id']==old['id']==early['id']
        assert old['stats']['raw12']==r['stats']['960F']
        for k in KEYS[:2]:assert early['stats'][k]==r['stats'][k]
        parity.append(get(destination(src,960)/'meta.json')['parity'])
    for sets,folder in [(rows,RESULT),(native,HERE/'native')]:
        summary=get(folder/'summary.json')
        for role in summary:
            group=[r for r in sets if r['role']==role or role=='previous120' and r['role'].startswith('lesion')]
            for mode in ['stats','fixed']:
                assert compare(group,mode,KEYS)==summary[role][mode]
        for r in sets:
            for mode in ['stats','fixed']:
                for k in KEYS:
                    s=r[mode][k]
                    assert s['tp']+s['fn']==r['annotated']
                    assert s['tp']+s['fp']<=r['pixels']
                    if r['annotated']:assert s['dice']==2*s['tp']/(2*s['tp']+s['fp']+s['fn'])
                    if cfg['cut'][k]==.7:assert s==r['fixed'][k]
    smoke=HERE/'smoke'
    m=get(smoke/'summary.json')
    assert sha(smoke/'outputs.npz')==m['archive'] and m['selection']==sha(RESULT/'selection.json')
    src,=[r for r in test if r['sha256']==m['source']]
    a,vs,_=read(src,KEYS)
    errors={}
    with np.load(smoke/'outputs.npz') as z:
        for k in ['matrix','fov']:assert np.array_equal(a[k],z[k])
        for k,v in vs.items():
            errors[k]=float(abs(v-z[k]).max())
            assert errors[k]<1e-5
            mask=z[k+'_mask']
            assert not mask[~a['fov']].any() and np.array_equal(mask[a['fov']],v>cfg['cut'][k])
            with Image.open(smoke/(k+'_mask.png')) as im:assert np.array_equal(np.asarray(im)>0,mask)
    verification=dict(train=299,eval=196,native=84,exact_duplicates=0,original_stats_matches=196,original_max_error=max(parity),smoke=src['image_id'],smoke_max_error=errors,selection=sha(RESULT/'selection.json'),
      models={str(n):sha(weights(n)/'net.pt') for n in SIDES},summaries=[sha(f/'summary.json') for f in [RESULT,HERE/'native']])
    print(verification)
    save(HERE/'verification.json',verification)
if __name__=='__main__':audit()
