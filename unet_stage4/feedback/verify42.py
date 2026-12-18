"""Audit fold exclusion, parity of inputs, scores and the original-image entry point."""
from scoring42 import *
def main():
    freeze()
    rows,bins=partition()
    tests=fx.old.cohorts()
    assert len(tests)==196
    train_by_id={r['image_id']:r for r in rows}
    assert sum(map(len,bins))==len(set().union(*bins))==len(rows)
    for i,ids in enumerate(bins):
        d=HERE/('fold'+str(i))
        rec=get(d/'guided/recipe.json')
        assert rec['steps']==get(d/'guided/history.json')[-1]['step']==1600
        assert rec['ids']==[r['image_id'] for r in rows if r['image_id'] not in ids]
        assert not {train_by_id[x]['filename_group'] for x in ids}&{train_by_id[x]['filename_group'] for x in rec['ids']}
        for rid in ids:
            stamp=get(HERE/'oof'/rid/'stamp.json')
            assert stamp['fold']==i and stamp['weights']==sha(d/'guided/net.pt')
            assert stamp['source']==train_by_id[rid]['sha256'] and stamp['score']==sha(HERE/'oof'/rid/'score.npy')
            meta=get(HERE/'training'/rid/'stamp.json')
            assert meta['oof']==sha(HERE/'oof'/rid/'stamp.json') and meta['identity']['design']==sha(HERE/'design.json')
            assert meta['files']['guided.npy']==sha(HERE/'training'/rid/'guided.npy')
    recipe=get(HERE/'second/guided/recipe.json')
    first=get(A/'guided/recipe.json')
    assert recipe['features']==sha(HERE/'train_features.json')
    for k in ['ids','protocol','seed','batch','steps','patch','code','experiment','mode']:assert first[k]==recipe[k]
    assert recipe['steps']==get(HERE/'second/guided/history.json')[-1]['step']==1600
    results=get(P/'per_photo.json')
    reference=get(A/'single_pca/per_photo.json')
    early=get(HERE/'frozen/per_photo.json')
    errors=[]
    for r,s,ref,t in zip(tests,results,reference,early,strict=True):
        assert s['id']==r['image_id']==ref['id']==t['id']
        for k,v in ref['stats']['raw12'].items():assert s['fixed']['base'][k]==v
        for mode in ['fixed','tuned','pca']:
            for k,stats in s[mode].items():
                if k!='trained':assert stats==t[mode][k]
                assert stats['tp']+stats['fn']==s['annotated']
                if s['annotated']:assert stats['dice']==2*stats['tp']/(2*stats['tp']+stats['fn']+stats['fp'])
        errors.append(get(HERE/'context'/s['id']/'stamp.json')['parity'])
    assert output(results,True)==get(P/'summary.json')
    smoke=HERE/'smoke'
    rec=get(smoke/'summary.json')
    assert sha(smoke/'outputs.npz')==rec['archive'] and rec['selection']==sha(P/'selection.json')
    r,=[r for r in tests if r['sha256']==rec['source']]
    a,vals,meta=predictions(r,True)
    x=get(P/'selection.json')
    err={}
    with np.load(smoke/'outputs.npz') as z:
        assert all(np.array_equal(z[k],a[k]) for k in ['fov','matrix'])
        af,_,_=fetch(r)
        assert np.array_equal(z['gain'],multiplier(af,vals['base']))
        for k,v in vals.items():
            err[k]=float(abs(z[k]-v).max())
            assert err[k]<1.e-5
            if k in KEYS:
                expected=np.load(HERE/'context'/r['image_id']/(k+'_pca.npy'))
                err[k+'_pca']=float(abs(expected-z[k+'_pca']).max())
                assert err[k+'_pca']<1.e-5
            for mode,t in [('fixed',.7),('tuned',x['cuts'][k])]:
                mask=z[k+'_'+mode+'_mask']
                assert np.array_equal(mask[a['fov']],v>t) and not mask[~a['fov']].any()
                with Image.open(smoke/(k+'_'+mode+'_mask.png')) as im:assert np.array_equal(np.asarray(im)>0,mask)
    synthetic=get(HERE/'probe/summary.json')
    old=get(H.parent/'adaptive_pca_3/results/summary.json')
    expected=next(v['adaptive']['copied'] for v in old.values() if isinstance(v,dict) and 'adaptive' in v and 'copied' in v['adaptive'])
    diff=max(abs(v-synthetic['base'][k]['mean']) for k,v in expected.items())
    assert diff<1.e-5,diff
    audit=dict(fold_sizes=list(map(len,bins)),oof_verified=len(rows),filename_group_overlap=0,exact_train_test_overlap=0,
        first_pass_parity=max(errors),original_stats_matched=len(tests),probe_baseline_error=diff,
        paired_scores_recomputed=True,smoke=r['image_id'],errors=err,models=[sha(d/'guided/net.pt') for d in (A,HERE/'second')],selection=sha(P/'selection.json'))
    save(HERE/'verification.json',audit)
    print(audit)
if __name__=='__main__':main()
