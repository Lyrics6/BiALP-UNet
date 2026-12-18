"""Summaries and paired factorial effects. All comparisons at equal development budgets."""
from eval531 import *
def aggregate531(rows,ll,mode,k):
    q='base' if k=='base' else mode+'_'+k
    targets=[a for a in ll if a['kind']=='EX' and a['scale']=='tiny']
    def select(g):return subset52(rows,g)
    ddr=select('DDR')
    normal=select('round_holdout')
    def vals(rr,g,m):return [r[g][mode][k][m] for r in rr if m in r[g][mode][k]]
    def mean(rr,g,m):return float(np.mean(vals(rr,g,m)))
    rec=dict(mode=mode,arm=k,**objects_summary53(targets,q))
    rec.update(dice=mean(ddr,'aligned','dice'),native_dice=mean(ddr,'native','dice'),recall=mean(ddr,'aligned','recall'),
        precision=mean(ddr,'aligned','precision'),EX_recall=mean(ddr,'aligned','EX_recall'),
        normal_regions=mean(normal,'native','components'),normal_fraction=mean(normal,'native','field_fpr'),
        normal_added=sum(vals(normal,'native','new_fp')),normal_changed=sum(x>0 for x in vals(normal,'native','new_fp')),
        normal_max=max(vals(normal,'native','new_fp')),total_gain=sum(vals(ddr,'native','new_tp')),total_false=sum(vals(ddr,'native','new_fp')))
    for g in ['fresh','lesion_confirm']:
        obj=objects_summary53(subset52(targets,g),q)
        rec[g+'_dice']=mean(select(g),'aligned','dice')
        for m in ['hits','covered25','n']:rec[g+'_'+m]=obj[m]
    rec['no7019_hits']=sum(a[q]>0 for a in targets if a['id']!='DDR_007-7019-400')
    rec['no7019_n']=sum(a['id']!='DDR_007-7019-400' for a in targets)
    rec['new25_from_zero']=sum(a['base']==0 and 4*a[q]>=a['size'] for a in targets)
    return rec
def report531():
    cfg=check531()
    rows=get(OUT/'photos.json')
    ll=get(OUT/'lesions.json')
    summary={};effects={};pairs=[];boot={}
    ddr=subset52(rows,'DDR')
    normal=subset52(rows,'round_holdout')
    tiny=[q for q in ll if q['kind']=='EX' and q['scale']=='tiny']
    for m in MODES:
        s=summary[m]={k:aggregate531(rows,ll,m,k) for k in ALL531}
        assert s['base']['hits']==67 and s['base']['covered25']==43 and s['base']['n']==566
        for k,t in s.items():
            print(m,k,t['hits'],t['covered25'],round(t['dice'],5),round(t['normal_regions'],2),round(100*t['normal_fraction'],4))
        ef=effects[m]={}
        for letter in 'ABCD':
            choices=[(k,k.replace(letter,'') or 'flat') for k in SWITCH if letter in k]
            assert len(choices)==8
            for a,b in choices:
                pairs.append(dict(mode=m,letter=letter,with_arm=a,without_arm=b,**{key:s[a][key]-s[b][key] for key in ['hits','covered25','dice','normal_regions','normal_fraction']}))
            ef[letter]={name:float(np.mean([s[a][name]-s[b][name] for a,b in choices])) for name in ['hits','covered25','dice','normal_regions','normal_fraction']}
        boot[m]={}
        for k in METHODS:
            def compare(rr,g,field):
                return paired([r[g][m][k][field]-r[g][m]['base'][field] for r in rr])
            def count(a):return sum(q['id']==a and q['base']==0 and q[m+'_'+k]>0 for q in tiny)
            boot[m][k]=dict(dice=compare(ddr,'aligned','dice'),normal_count=compare(normal,'native','components'),
                normal_fraction=compare(normal,'native','field_fpr'),new_hits_by_image=paired([count(r['id']) for r in ddr]))
    save(OUT/'summary.json',summary)
    save(OUT/'effects.json',effects)
    save(OUT/'paired.json',boot)
    write531('comparison.csv',[t for s in summary.values() for t in s.values()])
    write531('pairs.csv',pairs)
    write531('contribution.csv',[dict(mode=m,letter=j,**stats) for m,ef in effects.items() for j,stats in ef.items()])
if __name__=='__main__':report531()
