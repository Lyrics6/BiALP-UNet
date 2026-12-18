"""Post-selection check on the original 84 DDR and 32 RFMiD review photos."""
from combine import *
from predict import setup,load_model,scores,quantize
import torch
def data():
    pool=get('unet_stage4/protocol.json')['rows']+get('lesion_region_fusion_20261213/manifest.json')['rows']
    pool={r['image_id']:r for r in pool if r['role'] in ('fresh','lesion_confirm')}
    hashes={r['id']:r['native_sha256'] for r in table('stage5/stable56/masks.csv')}
    field={r['id']:int(r['area']) for r in table('stage5/error51/results/zones.csv') if r['grid']=='native' and r['zone']=='all'}
    seen={r['digest'] for r in get(H/'split.json') if r['role'] in ['fit','TJ','cal']}
    result=[]
    for r in table('stage5/stable56/per_image.csv'):
        if r['grid']!='native' or r['method']!='balanced_ML':continue
        key=r['id']
        if key in pool:
            p=Path(pool[key]['image_path']);ann=pool[key]['annotations']
        else:
            _,a,b=key.split('_')
            p=ROOT/'retina_centers/data/external/rfmid/images'/a/(b+'.png');ann={}
        assert sha(p)==get(ROOT/'stage5/error51/native'/(key+'.json'))['sig']['image']
        assert sha(p) not in seen
        base=ROOT/'stage5/stable56/masks/native'/(key+'.png')
        assert sha(base)==hashes[key]
        size=field[key]
        result.append((key,p,ann,base,size,r))
    assert len(result)==116 and len(pool)==84
    return result
def sample(row):
    key,p,ann,base,size,r=row
    a=decode(p)[:,:,::-1].copy()
    x,ok,box=features(a)
    x0,y0,w,h=box
    v=np.full((512,512,8),128,'uint8')
    v[y0:y0+h,x0:x0+w]=x
    ok0=np.zeros((512,512),'uint8')
    ok0[y0:y0+h,x0:x0+w]=ok
    return v,ok0,box
def judge(args):
    (key,p,ann,base,size,r),score,box=args
    old=mask_at(base)
    variants=merge(score,box,old,np.int64(size))
    gt=np.zeros_like(old)
    for path in ann.values():gt|=mask_at(path)
    rows=[]
    for arm in ['5.6','recall','size65','support','vote']:
        m=old if arm=='5.6' else old|native(variants[arm],old.shape)
        t=int(m[gt].sum());a=int(m.sum());g=int(gt.sum())
        if arm=='5.6':assert (t,a-t,g-t)==tuple(int(r[k]) for k in ('tp','fp','fn'))
        rows.append(dict(id=key,arm=arm,group='DDR84' if ann else 'normal32',field=size,tp=t,fp=a-t,fn=g-t,dice=2*t/max(a+g,1),precision=t/max(a,1),recall=t/max(g,1),fp_area=(a-t)/size))
    return rows
def main():
    setup()
    data0=data()
    nets={arm:[load_model(arm,k) for k in (range(1,6) if 'A' in arm else [0])] for arm in VOTES}
    cuts={arm:get(SCORES/arm/'done.json')['thresholds']['ensemble']['cuts'] for arm in VOTES}
    result=[]
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(data0),6):
            batch=data0[start:start+6]
            x,valid,boxes=zip(*pool.map(sample,batch))
            inp=torch.from_numpy(np.stack(x)).cuda()
            ok=torch.from_numpy(np.stack(valid)).cuda()
            preds={arm:quantize(torch.stack([scores(net,inp,'B' in arm) for net in models]).mean(0),ok) for arm,models in nets.items()}
            for v in pool.map(judge,[(row,[(preds[a][i],cuts[a]) for a in VOTES],boxes[i]) for i,row in enumerate(batch)]):result.extend(v)
            if start%24==0:print(start,len(result),flush=True)
    write(H/'review.csv',result)
    for group in ['normal32','DDR84']:
        for arm in ['5.6','recall','size65','support','vote']:
            rows=[r for r in result if r['group']==group and r['arm']==arm]
            print(group,arm,len(rows),*[round(mean(rows,k),6) for k in ['recall','precision','dice','fp_area']])
if __name__=='__main__':main()
