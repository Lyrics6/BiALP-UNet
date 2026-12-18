"""Exploratory ablation. Retain PCA as network input, remove late fusion."""
from factorial import *
from contrast import paired
import agreement,csv
OUT=ROOT/'single_pca'
KEYS=['base','raw5','raw12_fixed','C','raw12','input_A','input_B','input_AB','input_limited']
def additional(a,m,delta,cfg):
    c=m['raw12']
    u=a['specialist']>cfg['A']
    b=a['dark']>cfg['B']
    return dict(raw12_fixed=a['guided']>.725,input_A=c|u,input_B=c|b,input_AB=c|u|b,input_limited=c|delta)
def main():
    prior.init()
    cfg=config()
    rule=get(agreement.OUT/'selection.json')
    lock(OUT/'design.json',dict(keys=KEYS,code=sha(__file__),selection=sha(ROOT/'selection.json'),limited=sha(agreement.OUT/'selection.json'),
       plan='Exploratory after comparing raw12 and C. Reuse locked cutoffs. Check fixed raw5 threshold, then A, B, AB, and joint limited additions directly to raw12.'))
    rr=[]
    for r,previous in zip(old.cohorts(),get(P/'per_photo.json')):
        a=read_scores(r)
        y,labels=prior.truth(r,a)
        m=choices(a,cfg)
        m.update(additional(a,m,agreement.add(a,rule),cfg))
        s={k:measure(y,labels,m[k]) for k in KEYS}
        assert previous['id']==r['image_id']
        for k in ['base','raw5','raw12','C']:assert previous['stats'][k]==s[k]
        rr.append(dict(id=r['image_id'],role=r['role'],annotated=int(y.sum()),pixels=len(y),stats=s))
    lock(OUT/'per_photo.json',rr)
    summ={}
    for role in ['fresh','lesion_confirm','round_holdout','lesion_dev','previous120']:
        sub=[r for r in rr if r['role']==role or (role=='previous120' and r['role'].startswith('lesion'))]
        z=summ[role]=group(sub,KEYS)
        for k,v in z['stats'].items():
            if role!='round_holdout':
                v['covered10']=sum(r['stats'][k]['recall']>=.1 for r in sub)
                v['rescued10']=sum(r['stats']['base']['tp']==0 and r['stats'][k]['recall']>=.1 for r in sub)
                v['vs_base']=paired([r['stats'][k]['dice']-r['stats']['base']['dice'] for r in sub])
            if role in ['fresh','lesion_confirm','round_holdout']:
                print(role,k,*[round(v[x],5) for x in ['dice','precision','recall','MA_recall','HE_recall','misses','covered10','field_fpr'] if x in v])
    lock(OUT/'summary.json',summ)
    with (OUT/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        metrics=['tp','fp','fn','dice','recall','precision','field_fpr','MA_recall','HE_recall','EX_recall','SE_recall']
        w.writerow(['id','role','variant','annotated','pixels']+metrics)
        for r in rr:
            for k,s in r['stats'].items():w.writerow([r['id'],r['role'],k,r['annotated'],r['pixels']]+[s.get(v,'') for v in metrics])
if __name__=='__main__':main()
