"""Verify frozen splits, stage 5.1 consistency, arm accounting and single-image equivalence."""
from summary52 import *
def verify52():
    cfg=check52()
    protocol=get(D52/'protocol.json')
    assert set(protocol['dev'])==set().union(*protocol['heldout']) and len(protocol['dev'])==80
    assert not set(protocol['dev'])&{r['image_id'] for r in cases51()}
    for g in GRIDS:
        for j,m in enumerate(cfg['models'][g]):
            assert len(m['ids'])==60 and not set(m['ids'])&set(protocol['heldout'][j])
            assert set(m['ids'])|set(protocol['heldout'][j])==set(protocol['dev'])
    rows=get(R52/'all_photos.json')
    lesions=get(R52/'all_lesions.json')
    assert len(rows)==116 and len(lesions)==3410
    check={r['id']:r for r in get(R51/'photos.json')}
    for r in rows:
        for g in GRIDS:
            b=r[g]['base']
            old=check[r['id']][g]['all']
            assert b['fp']==old['fp'] and b['fn']==old['fn'] and b['tp']==old['gt']-old['fn']
            assert set(r[g])==set(ALL52)
            for k,v in r[g].items():
                for m in ['tp','fp']:
                    assert v[m]==b[m]-v['lost_'+m]+v['new_'+m]
                    if k in KEYS52 and 'C' not in k:assert v['new_'+m]==0
                    if k=='C':assert v['lost_'+m]==0
                assert v['tp']+v['fn']==r[g+'_gt']
    summary=get(R52/'summary.json')
    assert summary==summary52(rows,lesions)
    for k in ALL52:
        stat=summary['DDR']['stats'][k]
        for v in [stat['regions'],*stat['types'].values(),*stat['tiny'].values()]:
            assert v['hits']==v['base_hits']-v['lost']+v['rescued'] and v['covered25']<=v['hits']
    for g in GRIDS:
        for j in ['fresh','lesion_confirm']:
            if g=='aligned':assert summary[j]['stats']['base'][g]['dice']==get(R45/'summary.json')[j]['stats']['ED']['dice']
    assert summary['round_holdout']['stats']['base']['native']['total']['components']==865
    assert summary['DDR']['stats']['base']['tiny']['MA']['hits']==374
    with (R52/'photos.csv').open(encoding='utf-8-sig') as f:csvrows=list(csv.DictReader(f))
    assert len(csvrows)==116*2*len(ALL52)==len({(r['id'],r['arm'],r['grid']) for r in csvrows})
    sm=D52/'smoke'
    meta=get(sm/'summary.json')
    r,=[r for r in cases51() if r['sha256']==meta['source']]
    rid=r['image_id']
    assert meta['selection']==sha(R52/'selection.json')
    for g in GRIDS:
        t=read52(rid,g)
        prob=np.load(C52/rid/(g+'_prob.npy'))
        for k in ALL52:
            with Image.open(sm/(k+'_'+g+'.png')) as im:v=np.asarray(im)>0
            expected=full52(v.shape,t,choose52(t,prob,k,cfg))
            assert np.array_equal(v,expected),(g,k,int((v!=expected).sum()))
    out=dict(dev=80,folds=[len(z) for z in protocol['heldout']],test_overlap=0,baseline_matches=116,regions=3410,
        photo_rows=len(csvrows),frozen=KEYS52,exploratory=EXTRA52,smoke=rid,smoke_masks=len(ALL52)*2,summary=sha(R52/'summary.json'),
        code={p.name:sha(p) for p in D52.glob('*.py') if p.name not in ('gallery52.py','report52.py')})
    save(D52/'verification.json',out)
    print('OK',out['photo_rows'],out['smoke_masks'])
if __name__=='__main__':verify52()
