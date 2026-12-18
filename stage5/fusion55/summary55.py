from eval55 import *
def obj55(ll,name):
    missed=[r for r in ll if r['base']==0]
    return dict(n=len(ll),hits=sum(r[name]>0 for r in ll),quarter=sum(4*r[name]>=r['size'] for r in ll),
        added_hits=sum(r[name]>0 for r in missed),recovered_pixels=sum(r[name] for r in missed),
        all_pixels=sum(r['size'] for r in ll),hit_pixels=sum(r[name] for r in ll),missed_pixels=sum(r['size'] for r in missed),
        previously_found_added=sum(r[name]-r['base'] for r in ll if r['base']>0))
def stats55():
    cfg=checked55()
    rows=get(R55/'photos.json');objs=get(R55/'lesions.json')
    keys=list(rows[0]['aligned'])
    stats={};effects={}
    for g in ROLES52:
        rr=subset52(rows,g);ll=subset52(objs,g)
        parts={k:[r for r in ll if r['kind']==k] for k in TYPES}
        parts['tiny_MA']=[r for r in parts['MA'] if r['scale']=='tiny']
        parts['tiny_EX']=[r for r in parts['EX'] if r['scale']=='tiny']
        parts['all']=ll
        z=stats[g]={};e=effects[g]={}
        for name in keys:
            entry=z[name]=dict(n=len(rr));diff=e[name]={}
            for grid in GRIDS:
                items=[r[grid][name] for r in rr]
                p=entry[grid]={m:float(np.mean([v[m] for v in items if m in v])) for m in sorted(set().union(*(v.keys() for v in items)))}
                p['total_tp_added']=sum(v['new_tp'] for v in items)
                p['total_fp_added']=sum(v['new_fp'] for v in items)
                p['max_fp_added']=max(v['new_fp'] for v in items)
                p['changed']=sum(v['new_tp']+v['new_fp']>0 for v in items)
                if g in ['DDR','round_holdout']:
                    for m in (['dice','recall','precision','boundary_F1'] if ll and grid=='aligned' else ['field_fpr','components'] if not ll and grid=='native' else []):
                        diff[m]=paired([r[grid][name][m]-r[grid]['base'][m] for r in rr])
            if ll:entry['objects']={kind:obj55(part,name) for kind,part in parts.items()}
    table=[]
    for name in keys:
        q=stats['DDR'][name];a=q['aligned'];n=stats['round_holdout'][name]['native']
        t=dict(method=name,dice44=stats['fresh'][name]['aligned']['dice'],dice40=stats['lesion_confirm'][name]['aligned']['dice'],dice84=a['dice'],
            native_dice=q['native']['dice'],boundary=a['boundary_F1'],precision=a['precision'],recall=a['recall'],normal_fraction=n['field_fpr'],
            normal_regions=n['components'],normal_new_fp=n['total_fp_added'],positive_new_tp=q['native']['total_tp_added'],positive_new_fp=q['native']['total_fp_added'])
        for kind,v in q['objects'].items():
            for key in ['hits','quarter','added_hits','recovered_pixels','previously_found_added']:t[kind+'_'+key]=v[key]
        for kind in TYPES:t[kind+'_recall']=a[kind+'_recall']
        table.append(t)
        if name.startswith('balanced') or name=='base':
            print(name,round(a['dice'],6),*[t[k+'_added_hits'] for k in ['HE','MA','all']],round(n['components'],2),round(n['field_fpr']*100,4))
    save(R55/'summary.json',stats);save(R55/'effects.json',effects)
    write55('comparison.csv',table)
    contrasts=[]
    for mode in MODES55:
        for letter in ROUTES:
            for arm in SETS[1:]:
                if letter not in arm:continue
                k=mode+'_'+arm
                j=mode+'_'+arm.replace(letter,'') if len(arm)>1 else 'base'
                t1=next(r for r in table if r['method']==k)
                t2=next(r for r in table if r['method']==j)
                contrasts.append(dict(mode=mode,added=letter,prior=j,after=k,**{v:t1[v]-t2[v] for v in t1 if v!='method'}))
    write55('contrasts.csv',contrasts)
if __name__=='__main__':stats55()
