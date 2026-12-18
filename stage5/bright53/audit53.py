"""Check counts, base preservation, folds and the standalone prediction against the batch."""
from trial53 import *
def audit53():
    fx.prior.init()
    cfg=check53()
    v=get(R53/'verifier_selection.json')
    tr=get(D53/'train.json')
    folds=get(V53/'done.json')['folds']
    groups=ordered45()
    dev=groups[:80]
    test=groups[80:]
    assert len(set([r['sha256'] for r in groups]+[r['sig']['image'] for r in tr]))==len(tr)+len(groups)==495
    assert sorted(sum(folds,[]))==sorted(cfg['dev'])==sorted(v['dev'])
    assert len(tr)==299 and len(dev)==80 and len(test)==116
    rows=get(R53/'combined_photos.json')
    ll=get(R53/'combined_lesions.json')
    assert len(ll)==3410 and {r['id'] for r in rows}=={r['image_id'] for r in test}
    assert len(rows)==116
    assert sum(r['kind']=='EX' and r['scale']=='tiny' for r in ll)==566
    for r in ll:
        for k in ARMS53+['V']:
            for m in MODES53:assert r['base']<=r[m+'_'+k]<=r['size']
    for r in rows:
        for g in GRIDS:
            for m in MODES53:
                vals=r[g][m]
                assert len(vals)==14
                for s in vals.values():
                    assert s['tp']==vals['base']['tp']+s['new_tp'] and s['fp']==vals['base']['fp']+s['new_fp']
    smoke=D53/'smoke'
    source=get(smoke/'summary.json')['source']
    photo=next(r for r in test if r['sha256']==source)
    diff={}
    for g in GRIDS:
        a,t,y,labels,f,base=read53(photo,g)
        tv=readv53(photo,g)[1]
        checks=[(k,t['idx'][z>cfg['cuts']['standard'][k]]) for k,z in responses53(t)]
        checks+=[('V',tv['idx'][tv['score']>v['cuts']['standard']['V']]),('base',[])]
        for k,ix in checks:
            expected=base.copy();expected.ravel()[ix]=True
            image=np.asarray(Image.open(smoke/f'{k}_{g}.png'))>0
            diff[g+'_'+k]=int((expected^image).sum())
    print(diff)
    result=dict(training=299,dev=80,eval=116,folds=list(map(len,folds)),distinct_source_hashes=495,original_regions=3410,
        tiny_EX=566,checked_masks=len(rows)*2*3*14,base_preserved=True,smoke_photo=photo['image_id'],different_pixels=diff,
        combined=sha(R53/'combined.json'),selection=sha(R53/'selection.json'),verifier=sha(R53/'verifier_selection.json'))
    save(D53/'verification.json',result)
if __name__=='__main__':audit53()
