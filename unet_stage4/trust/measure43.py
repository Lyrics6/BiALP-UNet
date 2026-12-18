"""Fixed and calibrated comparisons, plus negative-pixel matching on development only."""
from predict43 import *
from contrast import paired
import csv
RESULT=T/'results'
MODES=['fixed','calibrated','matched']
def read(r,full):
    rid=r['image_id']
    d=T/'maps'/rid
    vals={}
    for part in (['early','late'] if full else ['early']):
        p=d/(part+'.npz')
        rec=get(d/(part+'.json'))
        assert rec['archive']==sha(p) and rec['sig']==dict(inputs=sha(T/'inputs'/rid/'stamp.json'),spec=sha(T/'design.json'),code=sha(T/'predict43.py'),weights=sha(GATE/'net.pt') if part=='late' else None)
        with np.load(p) as z:vals.update(dict(z))
    path=H/'inference'/rid/'reference.npz'
    assert sha(path)==get(path.parent/'fit_all.json')['reference']
    with np.load(path) as z:a={k:z[k] for k in ['fov','matrix']}
    d=FB/'context'/rid
    meta=get(d/'stamp.json')
    assert meta['files']['zones.npy']==sha(d/'zones.npy')
    zones=dict(zip(meta['zone_names'],np.load(d/'zones.npy')))
    y,labels=fx.prior.truth(r,a)
    return vals,y,labels,zones
def choose(rows,keys,full,folder):
    dev=[r for r in rows if r['role']=='lesion_dev']
    ids=[r['image_id'] for r in dev]
    assert ids==get(H/'selection.json')['dev'] and len(dev)==80
    grid=np.arange(1,1000,dtype='f')/1000
    curves=[];rates=[]
    for r in dev:
        vals,y,_,_=read(r,full)
        curves.append([fx.prior.curve(vals[k],y) for k in keys])
        def rate(t):
            a=np.sort(t[~y])
            return 1-np.searchsorted(a,grid,side='right')/len(a)
        rates.append([rate(vals[k]) for k in keys])
    dice=np.mean(curves,0)
    neg=np.mean(rates,0)
    target=neg[keys.index('base'),699]
    idx=[998-int(np.argmin(abs(v[::-1]-target))) for v in neg]
    idx[keys.index('base')]=699
    cuts=dict(fixed={k:.70 for k in keys},calibrated={k:fx.GRID[v.argmax()] for k,v in zip(keys,dice)},matched={k:(i+1)/1000 for k,i in zip(keys,idx)})
    assert cuts['calibrated']['base']==cuts['calibrated']['feedback']==.7
    if full:
        old=get(T/'early/selection.json')
        for mode in MODES:assert {k:cuts[mode][k] for k in EARLY}==old['cuts'][mode]
    lock(folder/'selection.json',dict(cuts=cuts,protocol=sha(T/'design.json'),code=sha(__file__),target=float(target),dev=ids,
        matched={k:float(neg[j,idx[j]]) for j,k in enumerate(keys)},grid=fx.GRID,dice={k:v.tolist() for k,v in zip(keys,dice)}))
    print(cuts,flush=True)
    return cuts
def one(r,full,cuts,ref):
    vals,y,labels,zones=read(r,full)
    result=dict(id=r['image_id'],role=r['role'],annotated=int(y.sum()),pixels=len(y),trust={})
    keys=METHODS if full else EARLY
    for mode in MODES:
        s=result[mode]={}
        for k in keys:
            v=vals[k]>cuts[mode][k]
            s[k]=previous.measure(y,labels,v,zones)
            for part in ['vessel','repair']:
                inside=y&zones[part]
                if inside.any():s[k][part+'_recall']=float(v[inside].mean())
    for k,old in [('base','base'),('feedback','both')]:
        for m,t in ref['fixed'][old].items():assert result['fixed'][k][m]==t,(r['image_id'],m)
    for region,ix in [('field',np.ones(len(y),bool)),('vessel',zones['vessel']),('repair',zones['repair']),('label',y),
                      ('new',(vals['feedback']>.7)&(vals['base']<=.7))]:
        if ix.any():
            result['trust'][region]={k:float(v[ix].mean()) for k,v in vals.items() if k not in keys}
    return result
def aggregate(rows,keys,mode):
    group=[dict(r,stats=r[mode]) for r in rows]
    z=fx.group(group,keys)
    for k in keys:
        s=z['stats'][k]
        if z['positive']:
            s['covered10']=sum(r[mode][k].get('recall',0)>=.1 for r in rows)
            s['rescued10']=sum(r[mode]['base']['tp']==0 and r[mode][k].get('recall',0)>=.1 for r in rows)
    pairs={k+'-base':[(k,'base')] for k in keys if k!='base'}
    pairs.update({k+'-feedback':[(k,'feedback')] for k in keys if k not in ['base','raw','average','feedback']})
    if 'C' in keys:
        pairs['C-average']=[('C','average')]
        for letter in 'ABC':
            pairs['mean_'+letter]=[(''.join(sorted(k.replace('feedback','')+letter)),k) for k in ARMS if letter not in k]
    z['paired']={}
    for key,comp in pairs.items():
        metrics={}
        for m in ['dice','recall','precision','field_fpr','vessel_fpr','repair_fpr','MA_recall','HE_recall']:
            diff=[sum(r[mode][end][m]-r[mode][start][m] for end,start in comp)/len(comp) for r in rows if m in r[mode]['base']]
            if diff:metrics[m]=paired(diff)
        z['paired'][key]=metrics
    return z
def summarize(results,full):
    summary={}
    keys=METHODS if full else EARLY
    for role in ['fresh','lesion_confirm','round_holdout','lesion_dev','previous120']:
        subset=[r for r in results if r['role']==role or role=='previous120' and r['role'].startswith('lesion')]
        g=summary[role]={m:aggregate(subset,keys,m) for m in MODES}
        g['trust']={}
        for reg in ['field','vessel','repair','label','new']:
            t=[r['trust'][reg] for r in subset if reg in r['trust']]
            if t:g['trust'][reg]={k:float(np.mean([s[k] for s in t])) for k in t[0]}
        if role in ['fresh','lesion_confirm','round_holdout']:
            for k,v in g['fixed']['stats'].items():
                print(role,k,*[round(v[m],6) for m in ['dice','recall','precision','MA_recall','HE_recall','misses','field_fpr','vessel_fpr'] if m in v],flush=True)
    return summary
def main(full):
    fx.prior.init()
    protocol()
    rows=fx.old.cohorts()
    folder=RESULT if full else T/'early'
    keys=METHODS if full else EARLY
    reference={r['id']:r for r in get(FB/'results/per_photo.json')}
    cuts=choose(rows,keys,full,folder)
    results=[one(r,full,cuts,reference[r['image_id']]) for r in rows]
    lock(folder/'per_photo.json',results)
    lock(folder/'summary.json',summarize(results,full))
    with (folder/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        metrics=['tp','fp','fn','dice','recall','precision','field_fpr','MA_recall','HE_recall','EX_recall','SE_recall','disc_fpr','repair_fpr','vessel_fpr','rim_fpr','vessel_recall','repair_recall','zero_hit']
        w.writerow(['id','role','method','threshold_mode','cut','annotated','pixels']+metrics)
        for r in results:
            for mode in MODES:
                for k,s in r[mode].items():w.writerow([r['id'],r['role'],k,mode,cuts[mode][k],r['annotated'],r['pixels']]+[s.get(m,'') for m in metrics])
if __name__=='__main__':main(sys.argv[1]=='full')
