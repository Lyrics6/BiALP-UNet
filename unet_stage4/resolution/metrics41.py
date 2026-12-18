"""Freeze cutoffs using 80 development cases, score matched factorial contrasts."""
from windows import *
from contrast import paired
import csv
RESULT=HERE/'results'
def read(r,keys,native=False):
    rid=r['image_id']
    ref=H/'inference'/rid/'reference.npz'
    assert sha(ref)==get(H/'inference'/rid/'fit_all.json')['reference']
    with np.load(ref) as data:a={k:data[k] for k in ['matrix','fov']}
    meta={}
    vals={}
    for key in keys:
        side=int(key[:-1])
        d=destination(r,side)
        if side not in meta:
            m=meta[side]=get(d/'meta.json')
            assert m['model']==sha(weights(side)/'net.pt') and m['source']==r['sha256'] and m['spec']==sha(HERE/'protocol.json')
        name=key[-1]+('_native' if native else '')
        p=d/(name+'.npy')
        assert sha(p)==meta[side]['files'][name]
        vals[key]=np.load(p,mmap_mode='r')
    return a,vals,meta
def select(rows,keys,folder):
    dev=[r for r in rows if r['role']=='lesion_dev']
    assert len(dev)==80 and [r['image_id'] for r in dev]==get(H/'selection.json')['dev']
    curves=[]
    for r in dev:
        a,vals,_=read(r,keys)
        y,_=fx.prior.truth(r,a)
        curves.append([fx.prior.curve(vals[k],y) for k in keys])
    avg=np.mean(curves,axis=0)
    cuts={k:fx.GRID[v.argmax()] for k,v in zip(keys,avg)}
    assert cuts['960F']==.7
    lock(folder/'selection.json',dict(cut=cuts,protocol=sha(HERE/'protocol.json'),scoring=sha(__file__),grid=fx.GRID,dev=[r['image_id'] for r in dev],curves=avg.tolist()))
    print('Thresholds',cuts,'dev',avg.max(1),flush=True)
    return cuts
def native_truth(r,a,shape):
    row=r if r['role']=='fresh' else fx.prior.dd[r['image_id']]
    f=np.asarray(Image.fromarray(a['fov'].astype('uint8')).transform(tuple(shape),Image.Transform.AFFINE,tuple(a['matrix'][:2].ravel()),resample=Image.Resampling.NEAREST))>0
    masks={}
    for k,p in row['annotations'].items():
        assert sha(p)==row['annotation_info'][k]['sha256']
        with Image.open(p) as im:
            assert im.size==tuple(shape)
            masks[k]=(np.asarray(im.convert('L'))>0)[f]
    return f,np.logical_or.reduce(list(masks.values())),masks
def assess(r,cuts,native=False):
    a,vals,meta=read(r,cuts,native)
    if native:
        f,y,labels=native_truth(r,a,meta[960]['shape'])
    else:y,labels=fx.prior.truth(r,a)
    out=dict(id=r['image_id'],role=r['role'],shape=meta[960]['shape'],annotated=int(y.sum()),pixels=len(y),stats={},fixed={})
    if not native:out['seconds']={key:meta[int(key[:-1])]['seconds'][key[-1]] for key in vals}
    for k,val in vals.items():
        if native:val=cv2.resize(val,tuple(meta[960]['shape']),interpolation=cv2.INTER_LINEAR)[f]
        out['stats'][k]=fx.measure(y,labels,val>cuts[k])
        out['fixed'][k]=fx.measure(y,labels,val>.7) if cuts[k]!=.7 else out['stats'][k]
    return out
def compare(sub,mode,keys):
    rr=[dict(r,stats=dict(r[mode],base=r[mode]['960F'])) for r in sub]
    z=fx.group(rr,keys)
    pairs={'window960':[('960W','960F',1)]}
    for n in ('1536','1920'):
        if n+'F' not in keys:continue
        pairs.update({n+'_resolution':[(n+'F','960F',1)],n+'_window':[(n+'W',n+'F',1)],n+'_both':[(n+'W','960F',1)],
           n+'_interaction':[(n+'W',n+'F',1),('960W','960F',-1)]})
    z['paired']={}
    for name,terms in pairs.items():
        cs={}
        for metric in ['dice','MA_recall','HE_recall','precision','recall','field_fpr']:
            v=[sum((r['stats'][k][metric]-r['stats'][base][metric])*w for k,base,w in terms) for r in rr if metric in r['stats']['base']]
            if v:cs[metric]=paired(v)
        z['paired'][name]=cs
    for k in keys:
        if 'seconds' in rr[0]:z['stats'][k]['median_seconds']=float(np.median([r['seconds'][k] for r in rr]))
        if z['positive']:z['stats'][k]['covered10']=sum(r['stats'][k].get('recall',0)>=.1 for r in rr)
    return z
def export(rows,keys,folder):
    lock(folder/'per_photo.json',rows)
    with (folder/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        metrics=['tp','fp','fn','dice','recall','precision','field_fpr','MA_recall','HE_recall','EX_recall','SE_recall','zero_hit']
        w.writerow(['id','role','width','height','variant','threshold_mode','annotated','pixels']+metrics)
        for r in rows:
            for mode in ['stats','fixed']:
                for k,s in r[mode].items():w.writerow([r['id'],r['role'],*r['shape'],k,mode,r['annotated'],r['pixels']]+[s.get(v,'') for v in metrics])
    summary={}
    for role in ['fresh','lesion_confirm','round_holdout','lesion_dev','previous120']:
        subset=[r for r in rows if r['role']==role or role=='previous120' and r['role'].startswith('lesion')]
        if not subset:continue
        summary[role]={m:compare(subset,m,keys) for m in ['stats','fixed']}
        if role in ('fresh','lesion_confirm','round_holdout'):
            for k,s in summary[role]['stats']['stats'].items():
                print(role,k,*[round(s[m],6) for m in ['dice','MA_recall','HE_recall','recall','precision','misses','field_fpr'] if m in s],flush=True)
    lock(folder/'summary.json',summary)
def main(mode):
    fx.prior.init()
    plan()
    rows=fx.old.cohorts()
    assert len({r['sha256'] for r in rows+get(H/'fit_all.json')['rows']})==495
    if mode=='native':
        cuts=get(RESULT/'selection.json')['cut']
        subset=[r for r in rows if r['role'] in ('fresh','lesion_confirm')]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as pool:
            results=list(pool.map(lambda r:assess(r,cuts,True),subset))
        export(results,KEYS,HERE/'native')
        return
    keys=KEYS[:int(mode)]
    folder=RESULT if len(keys)==6 else HERE/('first'+mode)
    cuts=select(rows,keys,folder)
    old={r['id']:r for r in get(A/'single_pca/per_photo.json')}
    results=[]
    for r in rows:
        z=assess(r,cuts)
        assert z['stats']['960F']==old[z['id']]['stats']['raw12']
        results.append(z)
    export(results,keys,folder)
if __name__=='__main__':main(sys.argv[1])
