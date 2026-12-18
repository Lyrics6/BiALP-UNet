"""Development-only choice. Candidate settings and controls are kept separately."""
from grow54 import *
def read54(r,g):
    d=CACHE54/r['image_id']
    fp=d/(g+'.npz')
    m=get(d/'ready.json')
    assert m['sig']['design']==sha(D54/'design.json') and m[g]==sha(fp)
    with np.load(fp) as z:
        idx=z['idx']
        flags=np.unpackbits(z['bits'],axis=1,count=len(idx)).astype(bool)
        return idx,dict(zip(z['keys'].tolist(),flags,strict=True))
def make54(masks,spec):
    return {k:np.logical_or.reduce([masks[j] for j in v]) for k,v in spec.items()}
def compact54(r):
    assert r['role']=='lesion_dev'
    info=[]
    for g in GRIDS:
        idx,masks=read54(r,g)
        y,labels,f=truth52(r,field44(r['image_id']),g)
        info.append((masks,y.ravel()[idx],int(y.sum()),int(f.sum()-y.sum())))
    n,lab,stat,_=cv2.connectedComponentsWithStats(np.uint8(labels['EX']))
    size=np.bincount(lab[f&labels['EX']],minlength=n)
    use=(size>0)&(2*np.sqrt(stat[:,4]/np.pi)*960/max(f.shape)<=3)
    return info,lab.ravel()[idx],size,use
def estimate54(data,spec):
    def one(arg):
        info,lab,size,use=arg
        rows=[]
        for j,(masks,y,gt,neg) in enumerate(info):
            rec=[]
            for key,pred in make54(masks,spec).items():
                area=int(pred.sum());tp=int((pred&y).sum())
                q=[2*tp/(gt+area),(area-tp)/neg]
                if j:
                    hits=np.bincount(lab[pred],minlength=len(size))
                    q.extend([int((hits[use]>0).sum()),int((4*hits[use]>=size[use]).sum())])
                rec.append(q)
            rows.append(rec)
        return rows
    measures=[one(d) for d in data]
    aligned,native=[np.array(x) for x in zip(*measures)]
    entries={}
    for i,k in enumerate(spec):
        a,b=aligned[:,i].mean(0),native[:,i].mean(0)
        entries[k]=dict(dice=float((a[0]+b[0])/2),aligned=float(a[0]),native=float(b[0]),fpr_a=float(a[1]),fpr_n=float(b[1]),
             hits=int(native[:,i,2].sum()),quarter=int(native[:,i,3].sum()))
    return entries
def write54(file,rows):
    with (RES54/file).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader();writer.writerows(rows)
def select54():
    policy=design54()
    fx.prior.init()
    rows=ordered45()[:80]
    assert [r['image_id'] for r in rows]==policy['dev']
    with ThreadPoolExecutor(3) as pool:data=list(pool.map(compact54,rows))
    assert sum(int(t[-1].sum()) for t in data)==886
    keys=list(data[0][0][0][0])
    trial=estimate54(data,{k:[k] for k in keys})
    ac=trial['AC']
    for name in HIGH:
        prev=check531()['performance']['standard'][name]
        for j in ('hits','quarter','dice','aligned','native'):assert abs(prev[j]-trial[name][j])<1e-8,(name,j)
    def evaluate(p):
        p['extra_fpr']=max(p['fpr_a']-ac['fpr_a'],p['fpr_n']-ac['fpr_n'])
        p['eligible']=bool(p['aligned']>=ac['aligned'] and p['native']>=ac['native'] and p['extra_fpr']<=policy['budget'] and p['dice']>ac['dice'])
    for p in trial.values():evaluate(p)
    def rank(p):return p['dice'],p['quarter'],-p['extra_fpr']
    chosen={}
    spec={k:[k] for k in ['AC','C','BC']}
    branch_names={'C':'assistC','BC':'assistBC'}
    for gate in ['edge','bright']+GATES:
        branch=branch_names.get(gate,gate)
        candidates=[gate+str(j) for j in range(4)]
        valid=[k for k in candidates if trial[k]['eligible']]
        # If no eligible threshold exists the best branch is reported as diagnostic only.
        q=max(valid or candidates,key=lambda k:rank(trial[k]))
        spec[branch]=[q]
        if valid:chosen[branch]=q
        if branch in ['edge','bright','open']:
            spec['flat_'+branch]=[dict(edge='rawE',bright='rawV',open='flat')[branch]+q[-1]]
    # Matched weak thresholds isolate the effect of C or BC corroboration.
    for gate in GATES[1:]:spec['same_'+gate]=[gate+spec['open'][0][-1]]
    for gate in GATES:
        branch=branch_names.get(gate,gate)
        for extra in [['edge'],['bright'],['edge','bright']]:
            name='+'.join([branch]+extra)
            spec[name]=[spec[k][0] for k in [branch]+extra]
    spec['edge+bright']=[spec[k][0] for k in ['edge','bright']]
    performance=estimate54(data,spec)
    for p in performance.values():evaluate(p)
    eligible=[k for k,p in performance.items() if p['eligible'] and all(j in chosen for j in k.split('+'))]
    primary=max(eligible,key=lambda k:rank(performance[k])) if eligible else 'AC'
    cfg=dict(design=sha(D54/'design.json'),code=sha(__file__),source='AC',primary=primary,
        chosen=chosen,spec=spec,performance=performance,eligible=eligible)
    lock(RES54/'selection.json',cfg)
    write54('dev_grid.csv',[dict(method=k,**p) for k,p in trial.items()])
    write54('dev_selected.csv',[dict(method=k,**p) for k,p in performance.items()])
    print('Primary',primary,chosen)
    for k in dict.fromkeys(['AC','edge','bright','open','assistC','assistBC','either','both',primary]):
        z=performance.get(k,trial.get(k));print(k,round(z['dice'],6),z['hits'],z['quarter'],round(z['extra_fpr'],6),z['eligible'])
if __name__=='__main__':select54()
