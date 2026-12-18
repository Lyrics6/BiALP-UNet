"""Paired replay. Freeze both sets of predictions before loading the DDR masks."""
from stages import *
from calibration import settings,fit,score_maps
from calibrate import read_raw,full
from assess import paired,average_precision_score,ex
from concurrent.futures import ProcessPoolExecutor
from PIL import Image

ARMS=KEYS+['conservative']
RESULT=RUN/'results'
GROUPS=['lesion_dev','lesion_confirm','DDR','round_holdout']
VERSIONS=['old','full','recalibrated']

def init_eval():
    global fixed,adjusted,dd,old,guard
    threadpool_limits(limits=1)
    fixed,adjusted=settings(),settings(True)
    dd={r['image_id']:r for r in get(DD/'protocol.json')['rows']}
    old={r['id']:r for r in get(STAGES/'results/per_photo.json')}
    guard={r['id']:r for r in get(STAGES/'results/conservative.json')['rows']}

def sample(a,repair,id):
    f=a['fov']
    disc=OD[f]<=36
    if id in dd:
        masks,outside=ex.truth(dd[id],a['matrix'],f)
        y=np.logical_or.reduce(list(masks.values()))[f]
        assert y.any()
    else:
        assert old[id]['role']=='round_holdout'
        y=np.zeros(f.sum(),bool)
    zones=dict(disc=disc,field=np.ones(len(y),bool),edge=border(f)[f]<12,vessel_repair=repair[f])
    return y,{k:z&~y for k,z in zones.items()}

def stats(a,sample_data,params,replay=None):
    y,zones=sample_data
    values,q=score_maps(a,params)
    out={}
    for k,v in values.items():
        p=v>q[k]
        tp=int((y&p).sum())
        m=dict(tp=tp,fp=int(p.sum()-tp),fn=int(y.sum()-tp),
               coverage=float(a['valid' if k in ('pilot','robust') else 'valid_new'].mean()))
        for name,zone in zones.items():
            m[name+'_fpr']=float(p[zone].mean()) if zone.any() else None
        if y.any():
            m.update(dice=2*tp/int(y.sum()+p.sum()),precision=tp/max(1,int(p.sum())),recall=tp/int(y.sum()),
                     ap=float(average_precision_score(y,v)) if replay is None else replay[k]['ap'])
        if replay is not None:
            for metric in set(m)&set(replay[k]):
                if m[metric]!=replay[k][metric]:
                    assert abs(m[metric]-replay[k][metric])<1e-10,(k,metric)
        out[k]=m
    return out,full(values['both']>q['both'],a['fov'])

def shared(a,b,y,images):
    # Use the old grid and its unchanged ground truth for every arm.
    mat=a['matrix']@np.linalg.inv(b['matrix'])
    def remap(mask):
        return np.asarray(preprocess.warp(Image.fromarray(mask.astype('uint8')),mat,(1024,762),True))>0
    area=a['fov']&remap(b['fov'])
    target=full(y,a['fov'])[area]
    out=dict(fraction=float(area.sum()/a['fov'].sum()),gt=int(target.sum()))
    for version,mask in zip(VERSIONS,images):
        p=(mask if version=='old' else remap(mask))[area]
        tp=int((target&p).sum())
        out[version+'_fpr']=float(p[~target].mean())
        if target.any():out[version+'_dice']=2*tp/int(target.sum()+p.sum())
    return out

def one(r):
    id=r['image_id']
    a,b=read_raw(r),read_new(r)
    base=load_stage(r)
    updated,d=prepared(r,['fov','matrix','repair_mask','centers'])
    for data,m in ((a,base),(b,updated)):
        for k in ('fov','matrix'):assert np.array_equal(m[k],data[k])
    sa,sb=sample(a,base['repair_mask'],id),sample(b,updated['repair_mask'],id)
    assert old[id]['gt']==sa[0].sum() and old[id]['role']==r['role']
    replay=dict(**old[id]['stats'],conservative=guard[id])
    previous,pa=stats(a,sa,fixed,replay)
    new,pb=stats(b,sb,fixed)
    tuned,pc=stats(b,sb,adjusted)
    return dict(id=id,role=r['role'],status=d['status'],risk=d['risk'],
        moved=float(np.linalg.norm(updated['centers']-base['centers']))>1e-6,
        gt_old=int(sa[0].sum()),gt_new=int(sb[0].sum()),common=shared(a,b,sa[0],[pa,pb,pc]),
        old=previous,full=new,recalibrated=tuned)

def aggregate(rows):
    result=dict(n=len(rows),moved=sum(r['moved'] for r in rows),
       additional=sum(r['status']!='retain' for r in rows),common_fov=float(np.mean([r['common']['fraction'] for r in rows])))
    for v in VERSIONS:
        result[v]={}
        for k in ARMS:
            result[v][k]={}
            for name in rows[0][v][k]:
                seq=[r[v][k][name] for r in rows if r[v][k][name] is not None]
                if seq:result[v][k][name]=float(np.mean(seq))
    for name in ['dice','fpr']:
        group=[r['common'] for r in rows if 'old_'+name in r['common']]
        if not group:continue
        for v in VERSIONS:
            result[v]['both']['shared_'+name]=float(np.mean([g[v+'_'+name] for g in group]))
        result['shared_'+name+'_n']=len(group)
    for v in VERSIONS[1:]:
        changes={}
        for name in result['old']['both']:
            def value(r,key):
                return r['common'].get(key+'_'+name[7:]) if name.startswith('shared_') else r[key]['both'].get(name)
            diff=[value(r,v)-value(r,'old') for r in rows if value(r,v)!=None and value(r,'old')!=None]
            if diff:
                m=paired(diff)
                m['higher']=m.pop('improved')
                m['lower']=len(diff)-m['higher']-m['ties']
                changes[name]=m
        result[v+'_minus_old']=changes
    return result

def main():
    targets=[r for r in jobs() if r['role']!='normal_calibration']
    assert len(targets)==152
    print('Calibration',fit(),flush=True)
    for key,val in get(STAGES/'design_ready.json')['code'].items():assert sha(PROJECT/key)==val
    prior=get(STAGES/'score_lock.json')
    for r in targets:
        id=r['image_id']
        assert sha(STAGES/'raw'/id/'quality.json')==prior['predictions'][id]
        read_new(r)
    lock(RUN/'score_lock.json',dict(predictions={r['image_id']:sha(RUN/'raw'/r['image_id']/'quality.json') for r in targets},
        files={str(p.relative_to(PROJECT)):sha(p) for p in [Path(__file__),HOME/'stages.py',HOME/'calibration.py',
        STAGES/'assess.py',STAGES/'conservative.py',DD/'experiment.py',STAGES/'score_lock.json',STAGES/'results/per_photo.json',
        STAGES/'results/conservative.json',RUN/'calibration.json',STAGES/'calibration.json']}))
    with ProcessPoolExecutor(3,initializer=init_eval) as pool:
        rows=[]
        for i,row in enumerate(pool.map(one,targets),1):
            rows.append(row)
            if i%20==0 or i==1:print('Paired',i,flush=True)
    result={}
    for role in GROUPS:
        group=[r for r in rows if r['role']==role or (role=='DDR' and r['role'].startswith('lesion'))]
        result[role]=aggregate(group)
        print(role,len(group))
        for v in VERSIONS:
            print(v,{k:round(x,7) for k,x in result[role][v]['both'].items() if k in ['ap','dice','precision','recall','disc_fpr','field_fpr','shared_dice']})
    lock(RESULT/'per_photo.json',rows)
    lock(RESULT/'summary.json',result)
    flat=[dict(id=r['id'],role=r['role'],status=r['status'],moved=r['moved'],version=v,method=k,**r[v][k],
          shared_dice=r['common'].get(v+'_dice') if k=='both' else None) for r in rows for v in VERSIONS for k in ARMS]
    with (RESULT/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in flat for k in r)))
        w.writeheader()
        w.writerows(flat)
if __name__=='__main__':main()
