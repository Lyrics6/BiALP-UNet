"""Reject overlap, cache drift and discrepancies between batch and original-image modes."""
from measure43 import *
def run():
    protocol()
    rows,bins=partition()
    byid={r['image_id']:r for r in rows}
    assert len(set().union(*bins))==sum(map(len,bins))==len(rows)==299
    held=get(T/'oof.json')
    assert held['code']==sha(T/'experts43.py') and held['folds']==sha(FB/'folds.json')
    for j,ids in enumerate(bins):
        d=folder(j)/'models/fit_all'
        trained=get(d/'recipe.json')
        guide=get(FB/('fold'+str(j))/'guided/recipe.json')
        assert trained['ids']==guide['ids']==[r['image_id'] for r in rows if r['image_id'] not in ids]
        assert trained['steps']==get(d/'history.json')[-1]['step']==1600
        assert not {byid[k]['filename_group'] for k in ids}&{byid[k]['filename_group'] for k in trained['ids']}
        for rid in ids:
            path=T/'oof'/rid
            cfg=get(path/'stamp.json')
            assert sha(path/'stamp.json')==held['archives'][rid]
            assert cfg['identity']['fold']==j and cfg['identity']['source']==byid[rid]['sha256']
            assert cfg['identity']['raw']==sha(d/'net.pt') and cfg['scores']==sha(path/'scores.npy')
            assert cfg['identity']['first']==sha(FB/'oof'/rid/'stamp.json')
            assert cfg['identity']['context']==sha(FB/'training'/rid/'stamp.json')
            assert get(FB/'training'/rid/'stamp.json')['oof']==cfg['identity']['first']
    assert get(GATE/'recipe.json')['ids']==[r['image_id'] for r in rows]
    assert get(GATE/'history.json')[-1]['step']==N_STEPS
    cuts=get(RESULT/'selection.json')['cuts']
    rr=get(RESULT/'per_photo.json')
    early=get(T/'early/per_photo.json')
    old=get(FB/'results/per_photo.json')
    test=fx.old.cohorts()
    assert len(test)==len(rr)==196 and len({r['sha256'] for r in rows+test})==495
    assert get(RESULT/'selection.json')['dev']==[r['image_id'] for r in test if r['role']=='lesion_dev']
    errs=[]
    maxerr=0.
    for r,z,e,reference in zip(test,rr,early,old,strict=True):
        rid=z['id']
        assert rid==r['image_id']==e['id']==reference['id']
        errs+=get(T/'inputs'/rid/'stamp.json')['error']
        for k,k0 in [('base','base'),('feedback','both')]:
            for m,v in reference['fixed'][k0].items():assert z['fixed'][k][m]==v
        for mode in MODES:
            assert {k:z[mode][k] for k in EARLY}==e[mode]
            for k,t in z[mode].items():
                assert t['tp']+t['fn']==z['annotated'] and t['tp']+t['fp']<=z['pixels']
                if z['annotated']:assert t['dice']==2*t['tp']/(2*t['tp']+t['fn']+t['fp'])
                if cuts[mode][k]==.70:assert z[mode][k]==z['fixed'][k]
        with np.load(T/'maps'/rid/'late.npz') as data:
            den=data['trust_raw']+data['trust_first']+data['trust_second']
            # Exclude alignment samples outside the original rectangular sensor.
            ok=den>.5
            maxerr=max(maxerr,float(np.max(abs(den[ok]-1))))
            assert np.all(data['effective_second']<=data['trust_second']+1e-6)
    assert maxerr<1e-5
    assert summarize(rr,True)==get(RESULT/'summary.json')
    with (RESULT/'per_photo.csv').open(encoding='utf-8-sig') as f:items=list(csv.DictReader(f))
    assert len(items)==len(rr)*len(METHODS)*3==len({(r['id'],r['method'],r['threshold_mode']) for r in items})
    smoke=T/'smoke'
    meta=get(smoke/'summary.json')
    assert sha(smoke/'outputs.npz')==meta['archive'] and meta['selection']==sha(RESULT/'selection.json')
    r,=[r for r in test if r['sha256']==meta['source']]
    err={}
    with np.load(smoke/'outputs.npz') as z:
        for part in ['early','late']:
            with np.load(T/'maps'/r['image_id']/(part+'.npz')) as v:
                for k in v.files:
                    err[k]=float(np.max(abs(z[k]-v[k])))
                    assert err[k]<1e-5
                    if k in METHODS:
                        for mode in MODES:
                            mask=z[k+'_'+mode+'_mask']
                            assert np.array_equal(mask[z['fov']],v[k]>cuts[mode][k]) and not mask[~z['fov']].any()
                            with Image.open(smoke/(k+'_'+mode+'_mask.png')) as im:assert np.array_equal(np.asarray(im)>0,mask)
    summary=dict(training=len(rows),folds=list(map(len,bins)),held_out_verified=299,group_overlap=0,exact_train_eval_overlap=0,eval=len(rr),
      threshold_images=80,baseline_matches=196,feedback_matches=196,expert_max_error=max(errs),weight_sum_max_error=maxerr,rows=len(items),
      smoke=r['image_id'],smoke_errors=err,model=sha(GATE/'net.pt'),summary=sha(RESULT/'summary.json'))
    save(T/'verification.json',summary)
    print(summary)
if __name__=='__main__':run()
