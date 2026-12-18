"""Evaluate the locked analysis copies. The two DDR cohorts were used previously by other experiments."""
from calibrate import *
from sklearn.metrics import average_precision_score
import experiment as ex
def init_scoring():
    global q,noise,ddrows
    threadpool_limits(limits=1)
    q,noise=load_calibration()
    ddrows={r['image_id']:r for r in get(DD/'protocol.json')['rows']}
def point(a,k):
    return a['valid_new'] if k in ('quality','both') else a['valid']
def one(r):
    a=read_raw(r)
    s=scores(a,noise)
    fov=a['fov']
    binary={k:s[k]>q[k] for k in KEYS}
    data=load_stage(r)
    assert np.array_equal(data['matrix'],a['matrix']) and np.array_equal(fov,data['fov'])
    disc=OD[fov]<=36
    edge=border(fov)[fov]<12
    repair=data['repair_mask'][fov]
    ring=(OD[fov]>36)&(OD[fov]<62)
    diag=get(ROOT/'raw'/r['image_id']/'quality.json')['details']
    result=dict(id=r['image_id'],role=r['role'],warnings=diag['warnings'],stats={})
    if r['role']=='round_holdout':
        y=np.zeros(int(fov.sum()),bool)
        labels={}
    else:
        masks,outside=ex.truth(ddrows[r['image_id']],a['matrix'],fov)
        labels={k:m[fov] for k,m in masks.items()}
        y=np.logical_or.reduce(list(labels.values()))
        assert y.any()
        result.update(gt_outside=int(outside))
    result.update(gt=int(y.sum()),disc_gt=int((y&disc).sum()),pixels=len(y))
    for k in KEYS:
        pred=binary[k]
        tp=int((y&pred).sum())
        fp=int((~y&pred).sum())
        fn=int((y&~pred).sum())
        values=dict(tp=tp,fp=fp,fn=fn,coverage=float(point(a,k).mean()))
        for zone,mask in dict(disc=disc,vessel_repair=repair,edge=edge,field=np.ones(len(y),bool),ring=ring).items():
            normal=~y&mask
            values[zone+'_fpr']=float(pred[normal].mean()) if normal.any() else None
            values[zone+'_lesion_hits']=int((y&pred&mask).sum())
        if y.any():
            values.update(ap=float(average_precision_score(y,s[k])),dice=2*tp/(2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/(tp+fn))
            for code,m in labels.items():
                values[code+'_recall']=float(pred[m].mean()) if m.any() else None
        result['stats'][k]=values
    return result
def paired(a):
    a=np.array(a)
    ii=np.random.default_rng(20261213).integers(0,len(a),size=(10000,len(a)))
    return dict(diff=float(a.mean()),ci95=np.percentile(a[ii].mean(1),[2.5,97.5]).tolist(),improved=int((a>0).sum()),ties=int((a==0).sum()))
def aggregate(rows):
    stats={}
    for k in KEYS:
        fields=sorted(set().union(*(x['stats'][k] for x in rows)))
        bins={f:[r['stats'][k].get(f) for r in rows if r['stats'][k].get(f) is not None] for f in fields}
        stats[k]={f:float(np.mean(v)) for f,v in bins.items() if v}
        stats[k]['disc_hits_sum']=sum(bins['disc_lesion_hits'])
    pairs={}
    for key,ref in [('quality','pilot'),('robust','pilot'),('both','pilot'),('both','robust'),('both','quality')]:
        pairs[key+'-'+ref]={}
        for f in ['ap','dice','recall','precision','disc_fpr','edge_fpr','field_fpr','vessel_repair_fpr']:
            if f not in stats[key]:continue
            a=[(r['stats'][key][f]-r['stats'][ref][f])*(-1 if f.endswith('_fpr') else 1) for r in rows if r['stats'][key][f] is not None]
            pairs[key+'-'+ref][f]=paired(a)
    return dict(n=len(rows),stats=stats,pairs=pairs,disc_lesion_pixels=sum(r['disc_gt'] for r in rows),
                disc_lesion_photos=sum(r['disc_gt']>0 for r in rows),center_flags=sum('landmark_unstable' in r['warnings'] for r in rows))
def main():
    design()
    load_calibration()
    targets=[r for r in jobs() if r['role']!='normal_calibration']
    records={}
    for r in targets:
        f=ROOT/'raw'/r['image_id']
        detail=get(f/'quality.json')
        assert detail['archive']==sha(f/'features.npz')
        records[r['image_id']]=sha(f/'quality.json')
    lock(ROOT/'score_lock.json',dict(design=sha(ROOT/'design_ready.json'),predictions=records,
        calibration=sha(ROOT/'calibration.json'),evaluator=sha(Path(__file__)),truth_reader=sha(DD/'experiment.py')))
    with ProcessPoolExecutor(4,initializer=init_scoring) as pool:
        allrows=list(pool.map(one,targets))
    result={}
    for role in ['round_holdout','lesion_dev','lesion_confirm']:
        group=[r for r in allrows if r['role']==role]
        result[role]=aggregate(group)
        print(role,len(group))
        for k,m in result[role]['stats'].items():
            print(k,{x:round(m[x],6) for x in ('ap','dice','recall','precision','disc_fpr','field_fpr','edge_fpr','coverage','disc_hits_sum') if x in m})
    lock(ROOT/'results'/'per_photo.json',allrows)
    lock(ROOT/'results'/'summary.json',result)
    flat=[dict(id=r['id'],role=r['role'],method=k,warnings='|'.join(r['warnings']),pixels=r['pixels'],gt=r['gt'],disc_gt=r['disc_gt'],**v) for r in allrows for k,v in r['stats'].items()]
    with (ROOT/'results'/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(x for r in flat for x in r)))
        w.writeheader()
        w.writerows(flat)
if __name__=='__main__':main()
