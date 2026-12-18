"""Score only after feedback has been fixed. The primary threshold remains 0.70."""
from infer42 import *
from contrast import paired
import csv
P=HERE/'results'
ALL=KEYS+['trained']
def predictions(r,full):
    rid=r['image_id']
    d=HERE/'context'/rid
    folder=HERE/'maps'/rid
    rec=get(d/'stamp.json')
    assert rec['identity']==dict(source=r['sha256'],design=sha(HERE/'design.json'))
    vals=dict(base=fx.read_scores(r)['guided'])
    for mode in (['frozen','trained'] if full else ['frozen']):
        info=get(folder/(mode+'.json'))
        model=HERE/'second' if mode=='trained' else A
        assert info['identity']==dict(weights=sha(model/'guided/net.pt'),context=sha(d/'stamp.json'),design=sha(HERE/'design.json'),code=sha(HERE/'infer42.py'))
        for k,h in info['files'].items():
            path=folder/(k+'.npy')
            assert sha(path)==h
            vals[k]=np.load(path)
    with np.load(H/'inference'/rid/'reference.npz') as f:a={k:f[k] for k in ['matrix','fov','pca']}
    return a,vals,rec
def select(items,full,folder):
    keys=ALL if full else KEYS
    ids=[];curves=[]
    for r in items:
        if r['role']!='lesion_dev':continue
        a,v,_=predictions(r,full)
        y,_=fx.prior.truth(r,a)
        ids.append(r['image_id'])
        curves.append([fx.prior.curve(v[k],y) for k in keys])
    assert ids==get(H/'selection.json')['dev'] and len(ids)==80
    means=np.mean(curves,axis=0)
    cuts={k:fx.GRID[v.argmax()] for k,v in zip(keys,means)}
    assert cuts['base']==.7
    if full:
        previous=get(HERE/'frozen/selection.json')
        assert {k:cuts[k] for k in KEYS}==previous['cuts']
    lock(folder/'selection.json',dict(design=sha(HERE/'design.json'),dev=ids,scoring=sha(__file__),fixed=.70,grid=fx.GRID,cuts=cuts,curves=means.tolist()))
    print('calibrated',cuts,means.max(1),flush=True)
    return cuts
def measure(y,labels,pred,zones):
    stat=fx.measure(y,labels,pred)
    for name,mask in zones.items():
        neg=mask&~y
        if neg.any():stat[name+'_fpr']=float(pred[neg].mean())
    return stat
def single(r,cuts,full,previous):
    a,v,meta=predictions(r,full)
    rid=r['image_id']
    d=HERE/'context'/rid
    y,labels=fx.prior.truth(r,a)
    def array(file):
        assert sha(d/file)==meta['files'][file]
        return np.load(d/file)
    zones=dict(zip(meta['zone_names'],array('zones.npy')))
    rec=dict(id=rid,role=r['role'],pixels=len(y),annotated=int(y.sum()),drop=meta['drop'],strong=meta['strong'],quality=meta['quality'],
        fixed={},tuned={},pca={})
    for k in cuts:
        rec['fixed'][k]=measure(y,labels,v[k]>.7,zones)
        rec['tuned'][k]=rec['fixed'][k] if cuts[k]==.7 else measure(y,labels,v[k]>cuts[k],zones)
        if k in KEYS:
            score=array(k+'_pca.npy')
            if k=='base':assert np.array_equal(a['pca'],score)
            rec['pca'][k]=measure(y,labels,score>1.,zones)
    for k,value in previous['stats']['raw12'].items():assert value==rec['fixed']['base'][k]
    return rec
def summary(sub,mode,keys):
    rows=[dict(r,stats=r[mode]) for r in sub]
    z=fx.group(rows,keys)
    for k in keys:
        s=z['stats'][k]
        if z['positive']:
            s['covered10']=sum(r['stats'][k].get('recall',0)>=.10 for r in rows)
            s['rescued10']=sum(r['stats']['base']['tp']==0 and r['stats'][k].get('recall',0)>=.10 for r in rows)
    pairs={k:[(k,'base',1)] for k in keys[1:]}
    pairs['both_minus_local']=[('both','local',1)]
    pairs['both_minus_global']=[('both','global',1)]
    pairs['interaction']=[('both','local',1),('global','base',-1)]
    if 'trained' in keys:pairs['retrain_only']=[('trained','both',1)]
    z['paired']={}
    for name,terms in pairs.items():
        comp={}
        for m in ['dice','recall','precision','MA_recall','HE_recall','field_fpr','disc_fpr','repair_fpr','vessel_fpr']:
            diff=[sum((r[mode][k][m]-r[mode][b][m])*w for k,b,w in terms) for r in rows if m in r[mode]['base']]
            if diff:comp[m]=paired(diff)
        z['paired'][name]=comp
    return z
def output(results,full):
    keys=ALL if full else KEYS
    out={}
    for role in ['fresh','lesion_confirm','round_holdout','lesion_dev','previous120']:
        rr=[r for r in results if r['role']==role or role=='previous120' and r['role'].startswith('lesion')]
        z=out[role]={mode:summary(rr,mode,KEYS if mode=='pca' else keys) for mode in ['fixed','tuned','pca']}
        z['feedback']={k:float(np.mean([r[k] for r in rr])) for k in ('drop','strong')}
        z['quality']={k:{m:float(np.mean([r['quality'][k][m] for r in rr])) for m in rr[0]['quality'][k]} for k in KEYS}
        if role in ['fresh','lesion_confirm','round_holdout']:
            for k in keys:
                s=z['fixed']['stats'][k]
                print(role,k,*[round(s[m],6) for m in ['dice','recall','precision','MA_recall','HE_recall','misses','field_fpr','disc_fpr','repair_fpr'] if m in s],flush=True)
    return out
def report(folder,results):
    with (folder/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        metrics=['tp','fp','fn','dice','recall','precision','field_fpr','MA_recall','HE_recall','EX_recall','SE_recall','disc_fpr','repair_fpr','vessel_fpr','rim_fpr','zero_hit']
        w.writerow(['id','role','method','mode','annotated','pixels','mean_weight_drop','strong_fraction']+metrics)
        for r in results:
            for mode in ['fixed','tuned','pca']:
                for k,s in r[mode].items():w.writerow([r['id'],r['role'],k,mode,r['annotated'],r['pixels'],r['drop'],r['strong']]+[s.get(m,'') for m in metrics])
def main(full):
    freeze()
    fx.prior.init()
    items=fx.old.cohorts()
    folder=P if full else HERE/'frozen'
    previous={r['id']:r for r in get(A/'single_pca/per_photo.json')}
    cuts=select(items,full,folder)
    results=[single(r,cuts,full,previous[r['image_id']]) for r in items]
    lock(folder/'per_photo.json',results)
    lock(folder/'summary.json',output(results,full))
    report(folder,results)
if __name__=='__main__':main(sys.argv[1]=='full')
