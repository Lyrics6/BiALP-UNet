"""Object and native pixel scores. Candidate outputs only become available to annotation scoring here."""
from core65 import *
AUD=D/'audit'
def evaluate(r,preds,detail=None):
    k=r['key']
    with np.load(AUD/(k+'.npz')) as a:
        p0,f0,field,g=map(int,a['ref'])
        truth=a['truth'].ravel();free=a['free'].ravel()
        idx=a['idx'];cells=a['cells'];cnt=a['counts']
    obj=get(AUD/(k+'.json'))
    before=np.array([v['before'] for v in obj])
    rows=[];records=[]
    for arm,m in preds.items():
        ids=np.flatnonzero(m)
        gain=int(truth[ids].sum());fp=f0+int(free[ids].sum())-gain;tp=p0+gain
        row=dict(id=k,group=r['role'],fold=r['fold'],arm=arm,tp=tp,fp=fp,gt=g,field=field,added_tp=gain,added_fp=fp-f0,
                 recall=tp/max(1,g),precision=tp/max(1,tp+fp),dice=2*tp/max(1,tp+fp+g),fp_area=fp/field)
        if obj:
            hit=before+np.bincount(idx,weights=cnt*m.ravel()[cells],minlength=len(obj)).astype('i8')
            assert hit.sum()==tp and (hit>=before).all()
            row['touched']=int((hit>0).sum())
            if detail is None or arm in detail:
                records.extend([dict(**v,arm=arm,hit=int(t),coverage=int(t)/v['area']) for v,t in zip(obj,hit)])
        else:row['touched']=0
        rows.append(row)
    return rows,records
def summary(rows,records):
    result=[]
    for arm in dict.fromkeys(r['arm'] for r in rows):
        sel=[r for r in rows if r['arm']==arm]
        out=dict(arm=arm)
        for group,n in [('TJ',60),('DDR84',84),('ddr',20),('normal32',32),('normal',16)]:
            a=[r for r in sel if r['group']==group]
            if not a:continue
            assert len(a)==n
            for field in ['recall','precision','dice','fp_area']:
                out[group+'_'+field]=mean(r[field] for r in a)
            for field in ['added_tp','added_fp','touched']:
                out[group+'_'+field]=sum(r[field] for r in a)
        items=[r for r in records if r['arm']==arm]
        if items:
            assert len(items)==2165
            for k in ['all','HE','SE','MA','EX','tiny','large','weak','largeHE','largeSE']:
                arr=[t for t in items if k=='all' or t['kind']==k or k=='tiny' and t['diameter']<=20 or k=='weak' and t['weak'] or t['large'] and k in ('large','large'+t['kind'])]
                out[k+'_n']=len(arr)
                out[k+'_hit']=sum(o['hit']>0 for o in arr)
                out[k+'_25']=sum(o['coverage']>=.25 for o in arr)
                out[k+'_new25']=sum(not o['before'] and o['coverage']>=.25 for o in arr)
                out[k+'_cov']=sum(o['hit'] for o in arr)/sum(o['area'] for o in arr)
        result.append(out)
    return result
def report(folder,rows,records):
    folder.mkdir(exist_ok=True)
    res=summary(rows,records)
    write(folder/'photos.csv',rows);write(folder/'objects.csv',records)
    write(folder/'summary.csv',res);dump(folder/'metrics.json',res)
    for v in res:
        print(v['arm'],*[round(v[k]*100,3) for k in ['TJ_recall','TJ_precision','TJ_dice','TJ_fp_area','DDR84_recall','DDR84_precision','normal32_fp_area','normal_fp_area'] if k in v],*[v[k] for k in ['all_hit','all_new25','large_hit','weak_hit'] if k in v])

