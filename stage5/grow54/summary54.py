from eval54 import *
def stats54():
    cfg,primary=check54()
    rows=get(RES54/'photos.json')
    ll=get(RES54/'lesions.json')
    masks=list(rows[0]['aligned'])
    stats={};tests={}
    for group in ROLES52:
        rr=subset52(rows,group)
        lesions=subset52(ll,group)
        tiny=[r for r in lesions if r['kind']=='EX' and r['scale']=='tiny']
        s=stats[group]={};t=tests[group]={}
        for k in masks:
            base=baseline54(k)
            a=s[k]=dict(n=len(rr))
            p=t[k]={}
            for g in GRIDS:
                values=[r[g][k] for r in rr]
                q=a[g]={m:float(np.mean([v[m] for v in values if m in v])) for m in sorted(set().union(*[z.keys() for z in values]))}
                q['added_tp']=sum(v['new_tp'] for v in values)
                q['added_fp']=sum(v['new_fp'] for v in values)
                if g=='aligned' and lesions:
                    for m in ['dice','boundary_F1']:
                        p[m]=paired([r[g][k][m]-r[g][base][m] for r in rr])
                if g=='native' and not lesions:
                    q['changed']=sum(v['new_fp']>0 for v in values)
                    q['largest']=max(v['new_fp'] for v in values)
                    q['worst_id']=max(rr,key=lambda r:r[g][k]['new_fp'])['id'] if q['largest'] else ''
                    for m in ['components','field_fpr']:p[m]=paired([r[g][k][m]-r[g][base][m] for r in rr])
            if lesions:
                for key,part in [('tiny',tiny),('all',lesions)]+[(j,[r for r in lesions if r['kind']==j]) for j in TYPES]:
                    a[key]=dict(n=len(part),hits=sum(r[k]>0 for r in part),quarter=sum(4*r[k]>=r['size'] for r in part),
                            pixels=sum(r[k] for r in part),added_hits=sum(r[k]>0 and r[base]==0 for r in part))
    save(RES54/'summary.json',stats)
    save(RES54/'paired.json',tests)
    table=[]
    for k in masks:
        z=stats['DDR'][k]
        n=stats['round_holdout'][k]['native']
        rec=dict(method=k,reference=baseline54(k),selected=int(k==primary),dice44=stats['fresh'][k]['aligned']['dice'],
                 dice40=stats['lesion_confirm'][k]['aligned']['dice'],dice84=z['aligned']['dice'],native_dice=z['native']['dice'],
                 boundary_F1=z['aligned']['boundary_F1'],recall=z['aligned']['recall'],precision=z['aligned']['precision'],
                 **{'tiny_'+m:v for m,v in z['tiny'].items()},all_hits=z['all']['hits'],all_quarter=z['all']['quarter'],
                 true_added=z['native']['added_tp'],false_added=z['native']['added_fp'],normal_components=n['components'],normal_fraction=n['field_fpr'],
                 normal_added=n['added_fp'],normal_changed=n['changed'],worst=n['worst_id'],worst_added=n['largest'])
        table.append(rec)
        if k in ['AC',primary]:print(rec)
    write54('comparison.csv',table)
    print(tests['DDR'][primary])
if __name__=='__main__':stats54()
