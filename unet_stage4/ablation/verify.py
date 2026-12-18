from factorial import *
import maps, agreement, single_pca
def verify():
    cfg=config()
    prior.init()
    all_rows=old.cohorts()
    rr=get(P/'per_photo.json')
    pre=get(ROOT/'early/per_photo.json')
    assert len(all_rows)==len(rr)==len(pre)==196
    for i,(r,s,t) in enumerate(zip(all_rows,rr,pre)):
        assert r['image_id']==s['id']==t['id']
        for k,v in t['stats'].items():assert s['stats'][k]==v
        assert set(s['stats'])==set(ARMS+EXTRA)
        for k,v in s['stats'].items():
            assert v['tp']+v['fn']==s['annotated']
            assert v['fp']+v['tp']<=s['pixels']
            if s['annotated']:assert v['dice']==2*v['tp']/(2*v['tp']+v['fp']+v['fn'])
        for a,b in [('base','A'),('base','B'),('A','AB'),('B','AB'),('C','AC'),('C','BC'),('AC','ABC'),('BC','ABC'),('AB_check','AB'),('ABC_check','ABC')]:
            assert all(s['stats'][a][key]<=s['stats'][b][key] for key in ['tp','fp'])
    contexts=[get(ROOT/'context'/r['image_id']/'stamp.json') for r in all_rows]
    model_sources={}
    tr=get(H/'fit_all.json')['rows']
    for name in ['guided','specialist']:
        model_sources[name]=get(ROOT/name/'recipe.json')
        assert model_sources[name]['ids']==[r['image_id'] for r in tr]
        assert model_sources[name]['steps']==get(ROOT/name/'history.json')[-1]['step']==1600
        assert model_sources[name]['features']==signature(name)
    for r in tr:
        d=ROOT/'training'/r['image_id']
        assert get(d/'decision.json')['source']==get(d/'stamp.json')['identity']['source']==r['sha256']
    assert len({r['sha256'] for r in all_rows+tr})==495
    folder=ROOT/'smoke_full'
    smoke=get(folder/'summary.json')
    assert smoke['archive']==sha(folder/'outputs.npz')
    assert smoke['selection']==sha(ROOT/'selection.json')
    row,=[r for r in all_rows if r['sha256']==smoke['source']]
    a=read_scores(row)
    errors={}
    with np.load(folder/'outputs.npz') as z:
        for k in ['matrix','fov']:assert np.array_equal(a[k],z[k])
        for k in ['fit_all','pca','dark','specialist','guided']:
            errors[k]=float(abs(z[k]-a[k]).max())
            assert errors[k]<1.e-5
        masks=choices(a,cfg)
        rule=get(agreement.OUT/'selection.json')
        assert smoke['agreement']==sha(agreement.OUT/'selection.json')
        extra=agreement.add(a,rule)
        masks.update(single_pca.additional(a,masks,extra,cfg))
        reference,=[s for s in get(single_pca.OUT/'per_photo.json') if s['id']==row['image_id']]
        y,labels=prior.truth(row,a)
        for k,v in reference['stats'].items():assert measure(y,labels,masks[k])==v
        for k in ['base','C']:masks[k+'_limited']=masks[k]|extra
        for k,mask in masks.items():
            assert np.array_equal(z[k+'_mask'][a['fov']],mask)
            assert not z[k+'_mask'][~a['fov']].any()
            with Image.open(folder/(k+'_mask.png')) as im:assert np.array_equal(np.asarray(im)>0,z[k+'_mask'])
    out=dict(training=len(tr),eval=len(rr),exact_overlap=0,steps=1600,pca_max_error=max(x['err'] for x in contexts),base_stats_matched=196,
        early_and_full_matched=True,smoke=row['image_id'],score_max_error=errors,binary_matched=list(masks),
        hashes={str(f.relative_to(ROOT)):sha(f) for f in list(ROOT.glob('*.py'))+list(P.glob('*.json'))+[ROOT/'selection.json',ROOT/'specialist/net.pt',ROOT/'guided/net.pt']})
    print({k:v for k,v in out.items() if k!='hashes'})
    save(ROOT/'verification.json',out)
if __name__=='__main__':verify()
