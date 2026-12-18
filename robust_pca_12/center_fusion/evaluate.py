"""Signed paired comparison, performed on saved outputs only."""
from evidence import *
import csv
def report():
    data=get(OUT/'predictions.json')
    assert data['code']==sha(OUT/'fusion.py') and data['reference']==sha(OUT/'reference.json')
    prev={t['id']:t for t in get(ROOT/'centers.json')['rows']}
    orig={r['image_sha256']:r for r in teacher() if not r['duplicate_of']}
    assert set(orig)==set(data['rows']) and len(orig)==408
    records=[]
    for sig,t in orig.items():
        a=data['rows'][sig]
        y=np.array([t['gt_fovea_x'],t['gt_fovea_y']],float)
        od=np.array([t['gt_od_x'],t['gt_od_y']],float)
        threshold=.05*a['diameter']
        record=dict(id=t['image_id'],photo=sig,split=t['original_split'],status=a['status'],reason=a['reason'],
                    limit=threshold,truth_x=y[0],truth_y=y[1])
        for key in ('raw','previous','auto','proposed','network_only','network_od'):
            value=np.array(a.get(key,a['previous']))
            record[key+'_x'],record[key+'_y']=value
            record[key]=float(np.linalg.norm(value-y))
            record[key+'_ok']=record[key]<=threshold
        assert np.allclose([np.linalg.norm(np.array(a['od'])-od),record['previous']],prev[record['id']]['new'],rtol=0,atol=1e-8)
        record['auto_gain']=record['previous']-record['auto']
        record['proposal_gain']=record['previous']-record['proposed']
        records.append(record)
    def summarize(rows):
        output=dict(n=len(rows))
        for k in ('raw','previous','auto','proposed','network_only','network_od'):
            errs=np.array([r[k] for r in rows])
            diff=errs-np.array([r['previous'] for r in rows])
            output[k]=dict(mean=float(errs.mean()),maximum=float(errs.max()),median=float(np.median(errs)),
                passed=sum(bool(r[k+'_ok']) for r in rows),improved=int((diff<0).sum()),same=int((diff==0).sum()),
                worsened=int((diff>0).sum()),largest_increase=float(max(0.,diff.max())),
                new_failures=sum(bool(r['previous_ok'] and not r[k+'_ok']) for r in rows),
                shifted=sum((r['previous_x'],r['previous_y'])!=(r[k+'_x'],r[k+'_y']) for r in rows))
        return output
    failures=[r for r in records if not r['previous_ok']]
    remaining=[r for r in records if r['previous_ok']]
    assert len(failures)==5 and len(remaining)==403
    groups={'all':records,'failures':failures,'remaining':remaining,'validation':[r for r in records if r['split']=='validation'],
            'development':[r for r in records if r['split']=='development']}
    stats={k:summarize(g) for k,g in groups.items()}
    stress=[]
    for trial in get(OUT/'stress_predictions.json'):
        count={'config':trial['config']}
        for k in ['auto','proposed']:
            changed,regress,new_failure,better=0,0,0,0
            for r in records:
                if r['photo'] not in trial['changed']:continue
                pt=trial['changed'][r['photo']][k]
                old=[r['previous_x'],r['previous_y']]
                if pt==old:continue
                changed+=1
                err=float(np.linalg.norm(np.array(pt)-[r['truth_x'],r['truth_y']]))
                if r['previous_ok']:
                    regress+=int(err>r['previous'])
                    new_failure+=int(err>r['limit'])
                else:better+=int(err<r['previous'])
            count[k]=dict(changed=changed,remaining_worse=regress,new_fail=new_failure,hard_improved=better)
        stress.append(count)
    for k in ('auto','proposed'):
        stats[k+'_sensitivity']=dict(n=len(stress),harmful_settings=sum(t[k]['remaining_worse']>0 for t in stress),
            max_worse=max(t[k]['remaining_worse'] for t in stress),max_new_failure=max(t[k]['new_fail'] for t in stress))
    lock(OUT/'results.json',dict(prediction_sha256=sha(OUT/'predictions.json'),summary=stats,hard_cases=failures,sensitivity=stress))
    with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    for section in ('all','failures','remaining','validation'):
        print(section,[(k,round(v['mean'],3),v['passed'],v['worsened'],v['shifted']) for k,v in stats[section].items() if k!='n'])
    print(stats['auto_sensitivity'],stats['proposed_sensitivity'])
if __name__=='__main__':report()
