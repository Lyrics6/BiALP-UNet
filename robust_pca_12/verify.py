"""Cross-check normal-model compatibility, retained masks and identical 081 results."""
from calibrate import *
def main():
    design()
    q,n=load_calibration()
    opt=get(ROOT/'conservative.json')
    assert opt['code']==sha(ROOT/'conservative.py') and opt['calibration']==sha(ROOT/'calibration.json')
    stamp=get(ROOT/'score_lock.json')
    assert stamp['evaluator']==sha(ROOT/'assess.py') and stamp['calibration']==sha(ROOT/'calibration.json')
    data=jobs()
    masks=get(ROOT/'results/per_photo.json')
    assert len(stamp['predictions'])==len(masks)==152
    known=set()
    for r in masks:
        assert r['id'] not in known
        known.add(r['id'])
        assert stamp['predictions'][r['id']]==sha(ROOT/'raw'/r['id']/'quality.json')
        for z in r['stats'].values():
            assert z['tp']+z['fn']==r['gt']
            assert z['fp']+r['gt']<=r['pixels']
    assert len(set(x['image_id'] for x in data))==len(data)==216
    usable=np.zeros(2,dtype=np.int64)
    model=Adaptive()
    print('Checking 216 feature maps and frozen stage inputs')
    matches=[]
    for i,r in enumerate(data):
        a=read_raw(r)
        assert a['fov'].dtype==bool
        for k in KEYS:
            valid=a['valid_new' if k in ['quality','both'] else 'valid']
            assert np.isfinite(a[k]).all() and (a[k]>=0).all() and (a[k][~valid]==0).all()
        usable+=(int(a['valid_new'].sum()),int(a['fov'].sum()))
        if i in [1,72,120,215]:
            x=load_stage(r)
            o=model.reconstruct(x['filled'],x['fov'])
            assert np.array_equal(x['fov'],a['fov'])
            assert np.array_equal(o['valid'][a['fov']],a['valid'])
            assert np.allclose(np.nan_to_num(o['residual'][a['fov']]),a['pilot'],rtol=0,atol=.00001)
            matches.append(r['image_id'])
    example=ROOT/'examples/f2fbaa805adc2997'
    meta=get(example/'summary.json')
    assert meta['analysis_sha256']==sha(example/'analysis.npz')
    assert meta['entry_sha256']==sha(ROOT/'predict.py')
    assert meta['diagnostics']['centers']['review']
    with np.load(example/'analysis.npz') as now,np.load(ROOT/'teacher081/f2fbaa805adc2997/analysis.npz') as old:
        for k in old.files:assert np.array_equal(old[k],now[k]),k
        f=now['fov']
        assert not (now['mask']&~f).any()
        assert not (now['conservative_mask']&~f).any()
        assert not (now['review']&now['mask']).any()
        assert not (now['disc_review']&now['conservative_mask']).any()
        assert np.all(now['weights'][f]>0) and np.all(now['weights'][~f]==0)
        assert np.array_equal(now['mask'],now['score']>1.)
    s=get(ROOT/'results/stress.json')
    assert len(s['rows'])==96
    output=dict(stages=216,arms=4,scored_images=len(masks),stress_trials=len(s['rows']),verified_pilot_pairs=matches,
        full_081_repeat_identical=True,valid_pixels=int(usable[0]),all_pixels=int(usable[1]),frozen_assets=get(ROOT/'design_ready.json')['assets'],
        receipts={p:sha(ROOT/p) for p in ['results/summary.json','results/conservative.json','results/stress.json','centers.json',
                  'score_lock.json','calibration.json','audit_centers.py','stress.py','conservative.py','predict.py']})
    save(ROOT/'results/verification.json',output)
    print('PASS',usable,matches)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
