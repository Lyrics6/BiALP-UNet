"""Stage 3 batch inference. Predictions are generated without lesion labels."""
from phase3 import *
from probe import PROBE,inject,measure
from concurrent.futures import ProcessPoolExecutor
import time

RAW=OUT/'predictions'
def init():
    global model
    threadpool_limits(1)
    model=AdaptivePCA()

def identity(r):
    return dict(protocol=sha(OUT/'design.json'),upstream=sha(RUN/'prepared'/r['image_id']/'metadata.json'))
def read(r):
    folder=RAW/r['image_id']
    stamp=get(folder/'result.json')
    assert stamp['identity']==identity(r) and sha(folder/'raw.npz')==stamp['sha256']
    with np.load(folder/'raw.npz') as z:return dict(z)
def generate(r):
    dest=RAW/r['image_id']
    if (dest/'result.json').exists():
        read(r)
        return
    a,c=get_input(r)
    f=a['fov']
    global_rgb=cached(r,f)
    out=model.predict(a,c,global_rgb)
    old=read_new(r)
    assert np.array_equal(old['fov'],f) and np.array_equal(a['matrix'],old['matrix'])
    stats=dict(identity=identity(r),fov=int(f.sum()),valid=int(out['valid'].sum()),
        global_only_support=int(out['global_ok'].sum()),context_thin=int((f&(out['context']<.25)).sum()),
        mean_global_weight=float(out['global_weight'][f].mean()))
    if r['role']=='round_holdout':
        base=get(PROBE/(r['image_id']+'.json'))
        inj,labels,dots=inject(c,f,r['sha256'])
        assert dots==base['dots'] and base['script']==sha(OUT/'probe.py')
        after=model.predict(a,inj)
        valid=f.copy()
        valid[f]=old['valid_new']
        assert valid.sum()==base['n']
        if not (out['valid'][valid].all() and after['valid'][valid].all()):
            # For isolated field fragments, compare clean error on identical support.
            valid&=out['valid']&after['valid']
            def baseline(z):
                return model.global_model.pair(z['rgb'],f,z['weights'],np.eye(3),False)[1]
            base['baseline']=measure(c,inj,baseline(c),baseline(inj),valid,labels,dots)
        assert valid[labels>0].all()
        stats['probe']={'baseline':base['baseline'],'blend':measure(c,inj,out['blend'],after['blend'],valid,labels,dots),
                        'adaptive':measure(c,inj,out['background'],after['background'],valid,labels,dots)}
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/'raw.npz',matrix=a['matrix'],fov=f,valid=out['valid'][f],local_ok=out['local_ok'][f],
        **{k:v[f] for k,v in out['raw'].items()})
    stats['sha256']=sha(dest/'raw.npz')
    save(dest/'result.json',stats)

def design():
    verify_assets(True)
    fit=get(MODEL/'fit.json')
    assert len(fit['inputs'])==124 and sha(MODEL/'local.npz')==fit['weights']
    assert fit['identity']['code']==sha(OUT/'fit_local.py')
    files=['inputs.py','fit_local.py','phase3.py','generate.py','global_fit.py','probe.py','score.py','model/fit.json','training.json']
    ref,cal=split()
    rows=cases()
    lock(OUT/'design.json',dict(code={p:sha(OUT/p) for p in files},base=sha(MANIFEST),base_run=sha(RUN/'protocol.json'),
        calibration='Spatial noise from 32, pooled normal pixel quantile 0.995 on disjoint 32 per arm',
        reference=[r['image_id'] for r in ref],threshold=[r['image_id'] for r in cal],
        masks='Whole aligned FOV. Zero response on unsupported pixels. No scoring of teacher examples.',
        primary='adaptive vs frozen full both. Same feature and calibration method. Local-only ablation.',
        optional='Select adaptive/contrast/detail by highest development mean Dice; lock before scoring earlier confirmation photos.',
        rows=[(dict(id=r['image_id'],role=r['role'],sha=r['sha256'])) for r in rows]))
if __name__=='__main__':
    design()
    start=time.monotonic()
    order={'normal_calibration':0,'lesion_dev':1,'lesion_confirm':2,'geometry_example':3,'round_holdout':4}
    with ProcessPoolExecutor(5,initializer=init) as pool:
        for i,_ in enumerate(pool.map(generate,sorted(cases(),key=lambda r:order[r['role']])),1):
            if i%20==0 or i==1:print('Reconstruction',i,round(time.monotonic()-start,1))
    print('Done',i)
