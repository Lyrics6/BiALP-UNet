"""Validate split, head isolation, data summaries, exact batch and photo replay."""
from native45 import *
def verify45():
    torch.set_num_threads(2)
    cfg=get(R45/'selection.json')
    recipe=design45()
    assert cfg['code']==sha(D45/'score45.py') and cfg['inference']==sha(D45/'infer45.py')
    assert cfg['design']==sha(D45/'design.json')
    assert cfg['dev']==get(R44/'selection.json')['dev']
    assert set().union(*recipe['heldout'])==set(cfg['dev']) and sum(map(len,recipe['heldout']))==80
    assert cfg['primary']==max(KEYS45,key=lambda k:cfg['dev_scores'][k]['dice'])
    assert len(KEYS45)==17 and len(set(KEYS45))==17
    for j,ids in enumerate(recipe['heldout']):
        trained=get(MODELS45/str(j)/'done.json')
        assert set(trained['ids'])==set(cfg['dev'])-set(ids)
        assert cfg['models'][j]==trained['model']
        net=load45(j,'cpu')
        with torch.no_grad():
            sample=torch.randn(128,5,8)
            ref=net(sample)
            for b,letter in enumerate(BLOCKS):
                other=sample.clone()
                other[:,b]=torch.randn(128,8)
                test=net(other)
                for i,k in enumerate(KEYS45):
                    if letter not in k:assert torch.equal(ref[i],test[i]),(letter,k)
    old={r['id']:r for r in get(R44/'per_photo.json')}
    rows=get(R45/'per_photo.json')
    assert len(rows)==196
    for row,r in zip(rows,ordered45(),strict=True):
        rid=row['id']
        assert rid==r['image_id'] and r['role']==row['role']
        d=C45/rid
        sig=get(d/'scores.json')['sig']
        assert sig['folds']==([j for j,ids in enumerate(recipe['heldout']) if rid in ids] or [0,1,2,3])
        assert sig['heads']==[cfg['models'][j] for j in sig['folds']]
        for k,v in old[rid]['matched']['soft'].items():assert row['stats']['standard'][k]==v
        for stat in row['stats'].values():
            assert stat['tp']+stat['fn']==row['annotated']
            assert stat['unmatched']<=stat['components']
    summary=get(R45/'summary.json')
    assert summary45(rows,ALL45)==summary
    for k,s in cfg['dev_scores'].items():
        assert abs(s['dice']-summary['lesion_dev']['stats'][k]['dice'])<1e-8 and s['fpr']<=cfg['target']
    with (R45/'per_photo.csv').open(encoding='utf-8-sig') as f:csvrows=list(csv.DictReader(f))
    assert len(csvrows)==len({(r['id'],r['arm']) for r in csvrows})==3920
    tiny=get(R45/'micro.json')
    normal=get(R45/'normal.json')
    assert tiny['code']==normal['code']==sha(D45/'native45.py')
    assert len(tiny['rows'])==65 and sum(r['n'] for r in tiny['rows'])==854 and len(normal['rows'])==32
    assert tiny['summary']['standard']['covered25']==338 and normal['summary']['standard']['extra']==25.5
    sm=D45/'smoke'
    meta=get(sm/'summary.json')
    r,=[r for r in ordered45() if r['sha256']==meta['source']]
    rid=r['image_id']
    assert meta['archive']==sha(sm/'outputs.npz') and meta['selection']==sha(R45/'selection.json')
    expected=np.load(C45/rid/'scores.npy')
    error={}
    with np.load(sm/'outputs.npz') as z:
        assert np.array_equal(z['fov'],field44(rid)['fov'])
        for i,k in enumerate(KEYS45):
            error[k]=int(np.max(abs(z['scores'][i].astype(int)-expected[i])))
            assert np.array_equal(z[k],expected[i]>cfg['cuts'][k]),(k,error[k])
    shape,values=raw_maps45(r,model('cuda'))
    nets=selected45([load45(j,'cuda') for j in range(4)],CHECK45)
    masks=dense45(field44(rid),features45(rid),values,shape,nets,CHECK45,cfg,'cuda')
    for k,v in masks.items():
        with Image.open(sm/(k+'_native_mask.png')) as im:assert np.array_equal(np.asarray(im)>0,v),k
    report=dict(exact_overlap=0,training=len(sets44()[0]),dev=80,heldout=[len(v) for v in recipe['heldout']],controls_matched=196,
        isolated_heads=17,rows=len(csvrows),micro=854,normal=32,smoke=rid,score_quantized_error=error,aligned_replay=17,native_replay=4,
        primary=cfg['primary'],summary=sha(R45/'summary.json'),entry=sha(D45/'run_image.py'))
    save(D45/'verification.json',report)
    print(report)
if __name__=='__main__':verify45()
