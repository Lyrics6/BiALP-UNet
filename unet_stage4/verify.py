"""Verify split independence, controls, thresholds and new-image repeatability."""
from evaluate import *
from run_image import config
def main():
    cfg=config()
    fit=get(H/'fit_all.json')['rows']
    small=get(H/'fit80.json')['rows']
    audit=get(H/'protocol.json')
    old=get(DD/'protocol.json')['rows']
    added=audit['rows']
    assert len(fit)==299 and len(small)==80 and fit[:80]==small
    assert len({r['filename_group'] for r in old+added})==len(old+added)
    assert len({r['sha256'] for r in old+added})==len(old+added)
    cases=cohorts()
    assert len({r['sha256'] for r in cases+fit})==len(cases+fit)
    assert set(cfg['dev'])=={r['image_id'] for r in old if r['role']=='lesion_dev'}
    assert set(cfg['dev']).isdisjoint(r['image_id'] for r in added)
    assert all('/train/' in Path(r['image_path']).as_posix() for r in fit)
    assert all('/val/' in Path(r['image_path']).as_posix() for r in added if r['role']=='fresh')
    assert get(H/'protocol.json')['original']==sha(DD/'protocol.json')
    assert get(H/'download.json')['list_hash']==sha(DD/'remote_listings.json')
    assert cfg['protocol']==sha(H/'protocol.json')
    assert len(list((H/'data').rglob('*.jpg')))+len(list((H/'data').rglob('*.tif')))==1735
    for name in NAME:
        model=verified_net(name,'cpu')
        folder=H/'models'/name
        recipe=get(folder/'recipe.json')
        assert recipe['steps']==get(folder/'history.json')[-1]['step']==1600
        assert recipe['ids']==[r['image_id'] for r in (fit if name=='fit_all' else small)]
    results=get(RESULT/'per_photo.json')
    summary=get(RESULT/'summary.json')
    pred={r['id']:r for r in results}
    assert len(results)==len(pred)==len(cases)
    oldstats=get(H.parent/'adaptive_pca_3/results/summary.json')
    for group in ['lesion_dev','lesion_confirm','previous120','round_holdout']:
        k='DDR' if group=='previous120' else group
        a=summary[group]['stats']['pca']
        b=oldstats[k]['stats']['detail']
        for field in ('dice','precision','recall','field_fpr'):
            if field in a:assert abs(a[field]-b[field])<1e-8,(field,group)
    rec=next(r for r in cases if r['image_id']=='DDR_007-6162-300')
    data=inputs(rec)
    sm=get(H/'smoke/summary.json')
    assert sha(H/'smoke/outputs.npz')==sm['archive'] and sm['source']==rec['sha256']
    delta={}
    with np.load(H/'smoke/outputs.npz') as z:
        assert np.array_equal(z['fov'],data['fov']) and np.array_equal(z['matrix'],data['matrix'])
        data['fusion']=fusion(data['fit_all'],data['pca'],cfg['weight'])
        for k,t in cfg['cutoffs'].items():
            delta[k]=float(np.max(abs(z[k][data['fov']]-data[k])))
            assert delta[k]<1.e-4 and np.array_equal(z[k+'_mask'][data['fov']],data[k]>t),(k,delta[k])
    for r in results:
        for k,v in r['stats'].items():
            assert v['tp']+v['fn']==r['annotated']
            if r['annotated']>0:assert abs(2*v['tp']/(2*v['tp']+v['fp']+v['fn'])-v['dice'])<1.e-10
    n=Counter(r['role'] for r in cases)
    assert n==dict(fresh=44,lesion_dev=80,lesion_confirm=40,round_holdout=32)
    assert len(list(csv.DictReader((RESULT/'per_photo.csv').open(encoding='utf-8-sig'))))==4*len(results)
    files=['acquire.py','protocol.json','selection.json','design.json','models/fit80/net.pt','models/fit_all/net.pt',
           'results/summary.json','results/per_photo.csv','results/per_photo.json','run_image.py','smoke/summary.json','verify.py']
    report=dict(cohorts=dict(n),training=len(fit),small=len(small),exact_photo_overlap=0,filename_group_overlap=0,
        duplicate_candidates=[r['id'] for r in audit['audit'] if r['excluded']],prior_photos_screened=audit['prior'],
        retained_files=1735,official_test_used=False,frozen_pca_matches=True,smoke_max_error=delta,
        checksums={p:sha(H/p) for p in files})
    save(H/'verification.json',report)
    print('Verified',n,'smoke errors',delta)
if __name__=='__main__':main()
