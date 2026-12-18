"""Photo-level paired intervals and real-sized rescue counts."""
from factorial import *
import csv
from itertools import product
def paired(x):
    x=np.array(x,dtype='f8')
    draw=np.random.default_rng(241213).integers(0,len(x),(10000,len(x)))
    lo,hi=np.quantile(x[draw].mean(1),[.025,.975])
    return dict(n=len(x),difference=float(x.mean()),lower=float(lo),upper=float(hi),higher=int((x>0).sum()),lower_count=int((x<0).sum()),ties=int((x==0).sum()))
def effects(rows):
    comparisons={}
    def compare(name,pairs):
        s={}
        for metric in ['dice','MA_recall','HE_recall','EX_recall','SE_recall','recall','precision','field_fpr']:
            vals=[np.mean([r['stats'][end][metric]-r['stats'][start][metric] for end,start in pairs])
                for r in rows if metric in r['stats']['base']]
            if vals:s[metric]=paired(vals)
        comparisons[name]=dict(pairs=pairs,metrics=s)
    for k in ARMS[1:]+EXTRA:compare(k+'-base',[(k,'base')])
    compare('raw12-raw5',[('raw12','raw5')])
    compare('ABC_check-ABC',[('ABC_check','ABC')])
    for letter in 'ABC':
        pairs=[(''.join(sorted(k.replace('base','')+letter)),k) for k in ARMS if letter not in k]
        compare('mean_'+letter,pairs)
        compare('full_'+letter,[pairs[-1]])
    return comparisons
def report(folder):
    rr=get(folder/'per_photo.json')
    keys=list(rr[0]['stats'])
    with (folder/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['id','role','annotated','pixels','variant','tp','fp','fn','dice','recall','precision','field_fpr','MA_recall','HE_recall','EX_recall','SE_recall','zero_hit']
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for r in rr:
            for k in keys:w.writerow(dict(id=r['id'],role=r['role'],annotated=r['annotated'],pixels=r['pixels'],variant=k,**r['stats'][k]))
    summary=get(folder/'summary.json')
    result={}
    for role in ['fresh','lesion_confirm','round_holdout','lesion_dev','previous120']:
        subset=[r for r in rr if role==r['role'] or role=='previous120' and r['role'].startswith('lesion')]
        assert group(subset,keys)==summary[role]
        part=result[role]={}
        if role in ['fresh','lesion_confirm','round_holdout'] and folder==P:part['paired']=effects(subset)
        if role!='round_holdout':
            positives=[r for r in subset if r['annotated']]
            part['miss_ids']=[r['id'] for r in positives if r['stats']['base']['tp']==0]
            part['rescue']={}
            for k in keys:
                hit=[r for r in positives if r['stats']['base']['tp']==0 and r['stats'][k]['tp']>0]
                part['rescue'][k]=dict(rescued=[r['id'] for r in hit],at_least_10pct=sum(r['stats'][k]['recall']>=.1 for r in hit),
                    only_one_pixel=sum(r['stats'][k]['tp']==1 for r in hit),all_at_least_10pct=sum(r['stats'][k]['recall']>=.1 for r in positives))
        else:
            part['normal']={k:dict(median=np.median([r['stats'][k]['field_fpr'] for r in subset]).item(),
                max=max(r['stats'][k]['field_fpr'] for r in subset),above_1pct=sum(r['stats'][k]['field_fpr']>.01 for r in subset)) for k in keys}
    save(folder/'contrast.json',result)
    for k in keys:
        u=result['fresh']['rescue'][k]
        print(k,len(u['rescued']),u['at_least_10pct'],u['only_one_pixel'],u['all_at_least_10pct'])
    if folder==P:
        for k in ['A-base','B-base','C-base','ABC-base','mean_A','mean_B','mean_C','raw12-raw5']:
            print(k,result['fresh']['paired'][k]['metrics']['dice'])
if __name__=='__main__':report(ROOT/'early' if 'early' in sys.argv else P)
