"""Export scientific segmentation comparisons and recompute combination statistics."""
from factorial import *
import agreement, contrast, single_pca
import csv
from PIL import Image
VIEWS=ARMS+['base_limited','C_limited']
def assemble():
    rows=get(P/'per_photo.json')
    added=get(agreement.OUT/'per_photo.json')
    once=get(single_pca.OUT/'per_photo.json')
    early=get(agreement.OUT/'early/per_photo.json')
    assert len(rows)==len(added)==len(early)==196
    for r,s,t,o in zip(rows,added,early,once,strict=True):
        assert r['id']==s['id']==t['id']==o['id'] and s['stats']['base']==t['stats']['base']
        r['stats'].update(o['stats'])
        for name in ['base','C']:
            r['stats'][name+'_limited']=s['stats'][name]
    out={}
    for role in ['fresh','lesion_confirm','lesion_dev','previous120','round_holdout']:
        subset=[r for r in rows if r['role']==role or role=='previous120' and r['role'].startswith('lesion')]
        block=group(subset,VIEWS)
        for k in VIEWS:
            s=block['stats'][k]
            if 'misses' in s:
                s['rescued10']=sum(r['stats']['base']['tp']==0 and r['stats'][k].get('recall',0)>=.10 for r in subset)
                s['covered10']=sum(r['stats'][k].get('recall',0)>=.10 for r in subset)
            metric='dice' if role!='round_holdout' else 'field_fpr'
            s['interval']=contrast.paired([r['stats'][k][metric]-r['stats']['base'][metric] for r in subset if metric in r['stats'][k]])
        out[role]=block
    save(P/'comparison.json',out)
    with (P/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        keys=['dice','recall','precision','misses','recovered','lost','rescued10','covered10','MA_recall','HE_recall','EX_recall','SE_recall','field_fpr']
        w=csv.writer(f)
        w.writerow(['role','n','variant']+keys)
        for role,block in out.items():
            for k,s in block['stats'].items():w.writerow([role,block['n'],k]+[s.get(v,'') for v in keys])
    with (P/'combined_per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        keys=['tp','fp','fn','dice','recall','precision','field_fpr','MA_recall','HE_recall','EX_recall','SE_recall']
        w.writerow(['id','role','variant','annotated','pixels']+keys)
        for r in rows:
            for k,s in r['stats'].items():w.writerow([r['id'],r['role'],k,r['annotated'],r['pixels']]+[s.get(v,'') for v in keys])
    return rows
def gallery(rows):
    prior.init()
    cfg=config()
    rule=get(agreement.OUT/'selection.json')
    rr={r['image_id']:r for r in old.cohorts()}
    panels=[]
    for r in rows:
        if r['role']!='fresh' or not r['stats']['base']['zero_hit']:continue
        item=rr[r['id']]
        a=read_scores(item)
        f=a['fov']
        y,masks=prior.truth(item,a)
        truth=np.zeros_like(f)
        truth[f]=y
        _,cc,stats,centers=cv2.connectedComponentsWithStats(np.uint8(truth))
        j=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        x,y0=np.rint(centers[j]).astype(int)
        x0,y0=max(0,min(x-64,f.shape[1]-128)),max(0,min(y0-64,f.shape[0]-128))
        box=np.s_[y0:y0+128,x0:x0+128]
        dest=ROOT/'gallery'/r['id']
        dest.mkdir(exist_ok=True,parents=True)
        base=np.asarray(Image.open(H/'gallery'/r['id']/'crop.png'))
        pred=choices(a,cfg)
        v=agreement.add(a,rule)
        pred.update(single_pca.additional(a,pred,v,cfg))
        for k in ['base','C']:pred[k+'_limited']=pred[k]|v
        for k in VIEWS+['raw12','input_limited']:
            state=r['stats'][k]
            assert state==measure(y,masks,pred[k])
            m=np.zeros_like(f)
            m[f]=pred[k]
            panel=np.uint8(base*.6)
            panel[truth[box]]=[33,236,208]
            panel[m[box]]=[255,117,47]
            panel[(truth&m)[box]]=255
            if k=='base':assert np.array_equal(panel,np.asarray(Image.open(H/'gallery'/r['id']/'fusion_crop.png')))
            Image.fromarray(panel).save(dest/(k+'.png'))
        panels.append(dict(id=r['id'],pixels=r['annotated'],types='/'.join(k for k,m in masks.items() if m.any()),
          stats={k:r['stats'][k] for k in VIEWS+['raw12','input_limited']}))
    assert len(panels)==10
    save(ROOT/'gallery/index.json',panels)
    print('Verified',len(panels),'baseline crops and',len(panels)*(len(VIEWS)+2),'method crops')
if __name__=='__main__':gallery(assemble())
