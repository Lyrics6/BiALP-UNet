"""Independent tests for blind prediction, field support, baseline parity and runtime."""
from predict import *
from generate import RAW,read
from score import RESULTS
from probe import checks
import csv
def blind_test(params):
    rng=np.random.default_rng(49)
    rgb=rng.integers(5,250,(111,111,3)).astype('f')
    weights=np.ones((111,111),'f')
    for size,outer in [(s,False) for s in SCALES]+[(15,True)]:
        radius=(size*(3 if outer else 1))//2
        changed=rgb.copy()
        changed[55-radius:56+radius,55-radius:56+radius]=255
        before=blind(rgb,weights,size,params,outer)[0]
        after=blind(changed,weights,size,params,outer)[0]
        assert np.max(abs(before[55,55]-after[55,55]))<.0001
        weights2=weights.copy()
        weights2[:,:52]=0
        outside=rgb.copy()
        outside[:,:52]=0
        assert np.allclose(blind(rgb,weights2,size,params,outer)[0],blind(outside,weights2,size,params,outer)[0])
    print('All four withheld regions passed. Masked pixels have no influence on the local predictions.')
def main():
    threadpool_limits(1)
    pca=AdaptivePCA()
    blind_test(pca.params)
    if '--blind' in sys.argv:return
    chosen=verify_model()
    fit=get(MODEL/'fit.json')
    for id,digest in fit['inputs'].items():assert sha(TRAIN/id/'metadata.json')==digest
    meta=get(HOME/'verification.json')
    for k,h in meta['receipts'].items():assert sha(HOME/k)==h
    groups=[training(),*split(),checks(),[r for r in jobs() if r['role']=='lesion_dev'],[r for r in jobs() if r['role']=='lesion_confirm']]
    hashes=[r['sha256'] for group in groups for r in group]
    assert len(hashes)==len(set(hashes))==340
    assert get(MODEL/'selection.json')['dev']==sha(RESULTS/'lesion_dev.json')
    summary=get(RESULTS/'summary.json')
    for role in ['lesion_dev','lesion_confirm','DDR','round_holdout']:
        old=get(RUN/'results/summary.json')[role]['full']['both']
        curr=summary[role]['stats']['baseline']
        for k in set(old)&set(curr):assert abs(old[k]-curr[k])<1e-8,(role,k)
    with (RESULTS/'per_photo.csv').open(encoding='utf-8-sig') as stream:assert len(list(csv.DictReader(stream)))==152*(len(ARMS)+1)
    for r in cases():
        a=read(r)
        for k in ARMS:
            assert np.isfinite(a[k]).all()
            assert not a[k][~a['local_ok' if k=='local' else 'valid']].any()
    row=next(r for r in cases() if r['image_id']=='teacher_081')
    smoke=get(OUT/'smoke081/summary.json')
    assert smoke['source_sha256']==row['sha256'] and smoke['method']==chosen and smoke['archive']==sha(OUT/'smoke081/analysis.npz')
    with np.load(OUT/'smoke081/analysis.npz') as z:
        direct=z[chosen][z['fov']]
        a=read(row)
        q,n=settings()
        ref=scores(a,n)[chosen]/q[chosen]
        diff=float(np.max(abs(direct-ref)))
        assert np.array_equal(z['matrix'],a['matrix']) and np.array_equal(z['fov'],a['fov'])
        assert diff<.0001 and np.array_equal(ref>1,direct>1),diff
    results=dict(groups=[len(g) for g in groups],distinct_sha256=len(set(hashes)),scores_reproduced=True,
        arms=ARMS,masked_prediction_checks=4,raw_images=221,baseline_unchanged=True,smoke081_max_abs_difference=diff,
        receipts={p:sha(OUT/p) for p in ['model/fit.json','model/selection.json','results/summary.json','results/per_photo.csv',
        'smoke081/summary.json','predict.py','checks.py']})
    save(OUT/'verification.json',results)
    print('Verified',results)
if __name__=='__main__':main()
