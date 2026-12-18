"""Post-hoc paired background ablation with the selected local detail score held fixed.
Never used to select parameters or a method. Reuses the old global and local fit.
"""
from score import *
from phase3 import structure_scores,blind
from calibrate import full
from background import feature
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import score
FOLDER=OUT/'matched'
def init():
    global model
    threadpool_limits(1)
    model=AdaptivePCA()
def generate_old(r):
    file=FOLDER/(r['image_id']+'.npz')
    if file.is_file():return
    a,c=get_input(r)
    f=a['fov']
    prev=read_new(r)
    y,x=np.nonzero(f)
    region=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    models=[]
    for size in SCALES:
        local,_=blind(c['rgb'][region].astype('f'),c['weights'][region],size,model.params)
        z=np.zeros_like(c['rgb'],dtype='f')
        z[region]=local
        models.append(z)
    bg=model.global_model
    blend=bg.pilot.blend*f
    local,context,covered=bg.pilot.peripheral(c['rgb'],f,f&(blend<1))
    valid=f&((blend==1)|(covered&(context>0)))
    assert np.array_equal(prev['valid_new'],valid[f])
    old_bg=np.clip(cached(r,f)*blend[:,:,None]+local*(1-blend[:,:,None]),0,255)
    ref=feature(c['rgb'],old_bg,valid)
    ref[~valid]=0
    assert np.max(abs(ref[f]-prev['both']))<.001
    _,detail=structure_scores(a,c,old_bg,models,valid)
    detail[~valid]=0
    np.savez_compressed(file,fov=f,valid=valid[f],detail=detail[f])
def load(r):
    with np.load(FOLDER/(r['image_id']+'.npz')) as z:return dict(z)
def init_evaluation():
    global thresholds,noise,dd
    threadpool_limits(1)
    thresholds=get(FOLDER/'cutoff.json')['detail']
    with np.load(FOLDER/'noise.npz') as z:noise=dict(z)
    dd={r['image_id']:r for r in get(DD/'protocol.json')['rows']}
def measure(r):
    data=load(r)
    f=data['fov']
    v=standardized(data['detail'],'detail',bands(f),f,noise)
    pred=v>thresholds
    rec=dict(id=r['image_id'],role=r['role'])
    if rec['id'] in dd:
        a=read(r)
        masks,_=ex.truth(dd[rec['id']],a['matrix'],f)
        y=np.logical_or.reduce(list(masks.values()))[f]
        hit=int((pred&y).sum())
        rec.update(dice=2*hit/int(pred.sum()+y.sum()),precision=hit/max(1,int(pred.sum())),recall=hit/int(y.sum()),
                   zero_hits=int(hit==0),ap=float(average_precision_score(y,v)))
    else:rec.update(field_fpr=float(pred.mean()),disc_fpr=float(pred[OD[f]<=36].mean()))
    return rec
def main():
    FOLDER.mkdir(exist_ok=True)
    lock(FOLDER/'protocol.json',dict(code=sha(__file__),after=sha(RESULTS/'summary.json'),model=sha(OUT/'design.json'),
        note='Post-hoc. Replace final background only. Same multi-scale channels, scoring and calibration rule.'))
    with ProcessPoolExecutor(5,initializer=init) as pool:
        for i,_ in enumerate(pool.map(generate_old,jobs()),1):
            if i%40==0 or i==1:print('Recomputed old background',i,flush=True)
    ref,cal=split()
    # Reuse the exact spatial noise routine in a process-local namespace.
    from types import FunctionType
    estim=FunctionType(score.spatial.__code__,dict(vars(score),read=load,ZONES=['detail']))
    n=estim(ref)
    np.savez_compressed(FOLDER/'noise.npz',**n)
    px=[]
    for r in cal:
        a=load(r)
        px.append(standardized(a['detail'],'detail',bands(a['fov']),a['fov'],n))
    lock(FOLDER/'cutoff.json',dict(detail=float(np.quantile(np.concatenate(px),.995))))
    with ProcessPoolExecutor(3,initializer=init_evaluation) as pool:
        rows=list(pool.map(measure,[r for r in jobs() if r['role']!='normal_calibration']))
    out={}
    for group in ['lesion_dev','lesion_confirm','round_holdout','DDR']:
        g=[r for r in rows if r['role']==group or group=='DDR' and r['role'].startswith('lesion')]
        stats={k:float(np.mean([r[k] for r in g])) for k in g[0] if k not in ['id','role']}
        if 'dice' in stats:
            stats['zero_hits']=sum(r['zero_hits'] for r in g)
            targets={r['id']:r['stats']['detail']['dice'] for role in ('lesion_dev','lesion_confirm') for r in get(RESULTS/(role+'.json'))}
            stats['new_minus_old']=paired([targets[r['id']]-r['dice'] for r in g])
        out[group]=stats
        print(group,stats)
    save(FOLDER/'results.json',dict(summary=out,rows=rows))
if __name__=='__main__':main()
