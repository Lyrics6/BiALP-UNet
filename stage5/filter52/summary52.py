"""Paired and per-arm accounting, independent of the threshold choice."""
from eval52 import *
ALL52=KEYS52+EXTRA52
ROLES52=['fresh','lesion_confirm','DDR','round_holdout']
def subset52(rows,role):
    return [r for r in rows if (r['role']!='round_holdout' if role=='DDR' else r['role']==role)]
def regionsummary52(ll,k):
    return dict(n=len(ll),base_hits=sum(z['base']>0 for z in ll),hits=sum(z[k]>0 for z in ll),
         covered25=sum(4*z[k]>=z['size'] for z in ll),lost=sum(z['base']>0 and z[k]==0 for z in ll),
         rescued=sum(z['base']==0 and z[k]>0 for z in ll),lost25=sum(4*z['base']>=z['size'] and 4*z[k]<z['size'] for z in ll),
         rescued25=sum(4*z['base']<z['size'] and 4*z[k]>=z['size'] for z in ll))
def summary52(rows,lesions):
    result={}
    for role in ROLES52:
        rr=subset52(rows,role)
        ll=subset52(lesions,role)
        record=result[role]=dict(n=len(rr),stats={},effects={})
        for k in ALL52:
            stat=record['stats'][k]={}
            for g in GRIDS:
                parts=[r[g][k] for r in rr]
                metrics=sorted(set().union(*(z.keys() for z in parts)))
                vals=stat[g]={m:float(np.mean([v[m] for v in parts if m in v])) for m in metrics}
                if ll:vals['misses']=sum(v['zero_hit'] for v in parts)
                vals['total']={m:sum(v[m] for v in parts) for m in metrics if m.endswith(('_fp','_tp','_gt')) or m in ('fp','tp','fn','components')}
            if ll:
                stat['regions']=regionsummary52(ll,k)
                stat['types']={m:regionsummary52([z for z in ll if z['kind']==m],k) for m in TYPES}
                stat['tiny']={m:regionsummary52([z for z in ll if z['kind']==m and z['scale']=='tiny'],k) for m in TYPES}
        pairs={k:[(k,'base')] for k in ALL52 if k!='base'}
        for c in 'ABCD':
            pairs['mean_'+c]=[(k,k.replace(c,'') or 'base') for k in KEYS52 if c in k]
            assert len(pairs['mean_'+c])==8
        for name,sets in pairs.items():
            out=record['effects'][name]={}
            for g,m in ([('aligned','dice'),('aligned','recall'),('aligned','precision'),('native','dice')] if ll else [('native','components'),('native','field_fpr')]):
                vals=[np.mean([r[g][k][m]-r[g][b][m] for k,b in sets]) for r in rr]
                out[g+'_'+m]=paired(vals)
    return result
def run52():
    rows=get(R52/'all_photos.json')
    lesions=get(R52/'all_lesions.json')
    result=summary52(rows,lesions)
    save(R52/'summary.json',result)
    table=[]
    for g in ROLES52:
        for k,v in result[g]['stats'].items():
            table.append(dict(group=g,arm=k,**{grid+'_'+m:t for grid in GRIDS for m,t in v[grid].items() if m!='total'},
                **v.get('regions',{}),**{m+'_'+a:t for m,b in v.get('types',{}).items() for a,t in b.items()}))
    write52('summary.csv',table)
    for k in ALL52:
        n=result['round_holdout']['stats'][k]['native']
        b=result['DDR']['stats'][k]
        print(k,*(round(result[g]['stats'][k]['aligned']['dice'],5) for g in ['fresh','lesion_confirm']),
          round(n['components'],2),round(n['field_fpr']*100,4),*[b['regions'][m] for m in ['hits','covered25','lost','rescued']],b['tiny']['MA']['hits'])
if __name__=='__main__':run52()
