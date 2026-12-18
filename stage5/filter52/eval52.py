"""Evaluate frozen heads and all switch combinations on both grids, including lesion rescues and losses."""
from fit52 import *
from contrast import paired
EXTRA52=['AD_safe','ABD_safe','ABCD_safe','balanced']
def choose52(t,prob,k,cfg):
    if k=='balanced':
        if not len(t['x']):return np.zeros(0,bool)
        small_cut=max(q['cut'] for q in cfg['grid'] if all(s['loss_regions']<=.01 for s in q['grids'].values()))
        extra,a,b,protect=t['flags'].astype(bool).T
        small=t['x'][:,cfg['names'].index('diameter')]<=6
        cut=np.where(small&(~b|protect),small_cut,cfg['cut'])
        return np.where(extra,prob>=.50,(~a|protect)&(prob>=cut))
    arm=k.split('_')[0]
    result=decisions52(t,prob,arm,cfg['cut'])
    if k in EXTRA52 and len(t['x']):
        def column(name):return t['x'][:,cfg['names'].index(name)]
        size=column('diameter')
        detail=(column('d_max')>=.39)|(column('resid_max')>=4)
        original=t['flags'][:,0]==0
        central=t['flags'][:,1]>0
        result|=original&~central&((size<=3)|((size<=6)&detail))
    return result
def check52():
    config51()
    protocol=get(D52/'protocol.json')
    assert protocol['features']==sha(D52/'regions52.py') and protocol['code']==sha(D52/'fit52.py')
    cfg=get(R52/'selection.json')
    assert cfg['protocol']==sha(D52/'protocol.json')
    return cfg
def load52(cfg):
    models={}
    for g in GRIDS:
        nets=[]
        for obj in cfg['models'][g]:
            p=F52/obj['file']
            assert sha(p)==obj['digest']
            nets.append(joblib.load(p))
        models[g]=nets
    return models
def probability52(nets,t):
    return np.mean([probabilities52(net,t) for net in nets],axis=0)
def full52(shape,t,keep):
    m=np.zeros(shape,bool)
    m.ravel()[t['loc']]=keep[t['ids']]
    return m
def objectrefs52(masks,f,t):
    out=[]
    for k,raw in masks.items():
        n,ids,stats,_=cv2.connectedComponentsWithStats(np.uint8(raw))
        size=np.bincount(ids[raw&f],minlength=n)
        valid=np.flatnonzero(size)
        index=ids.ravel()[t['loc']]
        for j in valid:
            diam=2*np.sqrt(stats[j,4]/np.pi)*960/max(f.shape)
            out.append((k,int(j),int(size[j]),bin51(diam),np.flatnonzero(index==j)))
    return out
def evaluate52(r,cfg,nets,prior,arms=KEYS52):
    rid=r['image_id']
    a=field44(rid)
    row=dict(id=rid,role=r['role'])
    f=a['fov']
    zones=zones45(rid)
    def expand(s):
        m=np.zeros_like(f);m[f]=s
        return m
    z=zones52(dict(fov=f,vessel_mask=expand(zones['vessel']),repair_mask=expand(zones['repair'])))
    vessel=z['vessel']
    near=z['near']&~vessel&(z['rim']>=12)&(z['disc']>=45)&(z['fovea']>=45)
    parts=dict(center=z['fovea']<15,macula=z['fovea']<45,near=near,vessel=vessel,repair=z['repair'])
    lesions=[]
    for g in GRIDS:
        t=read52(rid,g)
        prob=probability52(nets[g],t)
        if len(t['x']):assert cfg['names']==t['names'].tolist()
        np.save(C52/rid/(g+'_prob.npy'),prob)
        y,masks,field=truth52(r,a,g)
        loc=t['loc']
        assert field.ravel()[loc].all()
        truth=y.ravel()[loc]
        gt=int(y.sum())
        orig=t['flags'][t['ids'],0]==0
        if g=='native':
            with Image.open(N51/(rid+'.png')) as im:assert np.array_equal(full52(field.shape,t,t['flags'][:,0]==0),np.asarray(im)>0)
            regions=objectrefs52(masks,field,t)
            lesions=[dict(id=rid,role=r['role'],kind=k,index=j,size=n,scale=scale) for k,j,n,scale,_ in regions]
        else:
            zonespec={k:m.ravel()[loc] for k,m in parts.items()}
            denom={k:int((m&y).sum()) for k,m in parts.items()}
        labels={k:(m.ravel()[loc],int((m&field).sum())) for k,m in masks.items()}
        stats=row[g]={}
        row[g+'_pixels']=int(field.sum());row[g+'_gt']=gt
        cache={}
        for k in arms:
            flags=choose52(t,prob,k,cfg)
            token=flags.tobytes()
            if token in cache:
                old=cache[token]
                stats[k]=stats[old]
                if g=='native':
                    for item in lesions:item[k]=item[old]
                continue
            cache[token]=k
            pred=flags[t['ids']]
            hits=int((pred&truth).sum())
            fp=int(pred.sum())-hits
            keep=orig&~pred
            add=pred&~orig
            v=stats[k]=dict(tp=hits,fp=fp,fn=gt-hits,field_fpr=fp/(row[g+'_pixels']-gt),
                lost_tp=int((keep&truth).sum()),lost_fp=int((keep&~truth).sum()),new_tp=int((add&truth).sum()),new_fp=int((add&~truth).sum()))
            if gt:
                v.update(dice=2*hits/(gt+hits+fp),precision=hits/max(1,hits+fp),recall=hits/gt,zero_hit=int(hits==0))
                for ty,(mask,count) in labels.items():
                    if count:v[ty+'_recall']=int((mask&pred).sum())/count
            if g=='aligned':
                for p,m in zonespec.items():
                    v[p+'_fp']=int((pred&m&~truth).sum())
                    v[p+'_tp']=int((pred&m&truth).sum())
                    v[p+'_gt']=denom[p]
            if g=='native':
                for item,rec in zip(lesions,regions):item[k]=int(pred[rec[-1]].sum())
            if g=='aligned' or not gt:
                v['components']=components45(full52(field.shape,t,flags))
            if k=='base' and g=='aligned':
                old=prior[rid]['stats']['ED']
                for metric in old.keys()&v.keys():assert old[metric]==v[metric],(rid,k,metric)
    return row,lesions
def write52(name,data):
    with (R52/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for z in data for k in z)))
        w.writeheader();w.writerows(data)
def eval52(supplement=False):
    cfg=check52()
    nets=load52(cfg)
    fx.prior.init()
    prior={r['id']:r for r in get(R45/'per_photo.json')}
    rows=[];lesions=[]
    start=time.monotonic()
    arms=KEYS52+EXTRA52 if supplement else KEYS52
    with ThreadPoolExecutor(3) as pool:
        for i,(row,ll) in enumerate(pool.map(lambda r:evaluate52(r,cfg,nets,prior,arms),cases51()),1):
            rows.append(row);lesions.extend(ll)
            if i%20==0 or i==1:print(i,len(lesions),round(time.monotonic()-start,1))
    assert len(lesions)==3410
    old={(q['id'],q['kind'],q['index']):q for q in get(R51/'lesions.json')}
    for q in lesions:
        b=old[q['id'],q['kind'],q['index']]
        assert (b['visible'],b['hit'],b['scale'])==(q['size'],q['base'],q['scale'])
    if supplement:
        first=get(R52/'photos.json')
        for a,b in zip(first,rows,strict=True):
            for g in GRIDS:assert a[g]=={k:b[g][k] for k in KEYS52}
        for a,b in zip(get(R52/'lesions.json'),lesions,strict=True):assert all(b[k]==v for k,v in a.items())
        save(R52/'all_photos.json',rows)
        save(R52/'all_lesions.json',lesions)
    else:
        save(R52/'photos.json',rows)
        save(R52/'lesions.json',lesions)
    write52('lesions.csv',lesions)
    write52('photos.csv',[dict(id=r['id'],role=r['role'],grid=g,arm=k,**v) for r in rows for g in GRIDS for k,v in r[g].items()])
    print('done',len(rows),len(lesions))
if __name__=='__main__':eval52('supplement' in sys.argv)
