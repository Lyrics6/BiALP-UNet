from eval53 import *
def objects_summary53(ll,q):
    n=len(ll)
    return dict(n=n,hits=sum(z[q]>0 for z in ll),covered25=sum(4*z[q]>=z['size'] for z in ll),
        new_hits=sum(z[q]>0 and z['base']==0 for z in ll),new25=sum(4*z[q]>=z['size'] and 4*z['base']<z['size'] for z in ll),
        total_pixels=sum(z['size'] for z in ll),hit_pixels=sum(z[q] for z in ll),photos_hit=len({z['id'] for z in ll if z[q]>0}))
def summarize53(rows,lesions):
    result={}
    for mode in MODES53:
        result[mode]={}
        for group in ROLES52:
            rr=subset52(rows,group)
            ll=subset52(lesions,group)
            parts={k:[z for z in ll if z['kind']==k] for k in TYPES}
            parts.update(tiny_EX=[z for z in parts['EX'] if z['scale']=='tiny'],tiny_MA=[z for z in parts['MA'] if z['scale']=='tiny'],all=ll)
            out=result[mode][group]=dict(n=len(rr),stats={},effects={})
            for k in ALL53:
                rec=out['stats'][k]={}
                for g in GRIDS:
                    items=[r[g][mode][k] for r in rr]
                    val=rec[g]={m:float(np.mean([v[m] for v in items if m in v])) for m in sorted(set().union(*(v.keys() for v in items)))}
                    val['total']={m:sum(v[m] for v in items) for m in ['new_tp','new_fp','tp','fp','fn']+(['disc_fp'] if g=='aligned' else [])}
                    val['extra_precision']=val['total']['new_tp']/max(1,val['total']['new_tp']+val['total']['new_fp'])
                if ll:
                    q='base' if k=='base' else mode+'_'+k
                    rec['objects']={j:objects_summary53(z,q) for j,z in parts.items()}
            pairs={k:[(k,'base')] for k in ARMS53}
            for j in 'CD':
                pairs['mean_'+j]=[(k,k.replace(j,'')) for k in ARMS53 if j in k]
            pairs['AB-B']=[('AB','B')]
            for name,steps in pairs.items():
                records=out['effects'][name]={}
                for g,m in ([('aligned','dice'),('aligned','precision'),('aligned','recall'),('aligned','EX_recall'),('aligned','SE_recall'),('native','dice')] if ll else [('native','components'),('native','field_fpr')]):
                    vals=[np.mean([r[g][mode][a][m]-r[g][mode][b][m] for a,b in steps]) for r in rr if m in r[g][mode]['base']]
                    records[g+'_'+m]=paired(vals)
    return result
def main53():
    cfg=check53()
    s=summarize53(get(R53/'photos.json'),get(R53/'lesions.json'))
    save(R53/'summary.json',s)
    report=[]
    for mode in MODES53:
        for group in ROLES52:
            for k,v in s[mode][group]['stats'].items():
                report.append(dict(group=group,mode=mode,arm=k,**{g+'_'+m:z for g in GRIDS for m,z in v[g].items() if m!='total'},
                    **{j+'_'+m:z for j,st in v.get('objects',{}).items() for m,z in st.items()}))
        for k in (ALL53 if mode=='standard' else ['base','B',cfg['primary'],'ABCD']):
            stat=s[mode]['DDR']['stats'][k]
            t=stat['objects']['tiny_EX']
            n=s[mode]['round_holdout']['stats'][k]['native']
            print(mode,k,*(round(s[mode][g]['stats'][k]['aligned']['dice'],4) for g in ['fresh','lesion_confirm']),
                round(stat['aligned']['EX_recall'],4),t['hits'],t['covered25'],round(n['components'],2),round(100*n['field_fpr'],4))
    write53('summary.csv',report)
if __name__=='__main__':main53()
