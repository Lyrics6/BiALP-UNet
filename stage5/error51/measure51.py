"""Error attribution at native resolution with an exact reproduction of the aligned reference."""
from replay51 import *
from collections import Counter,defaultdict
import csv
from concurrent.futures import ThreadPoolExecutor
TYPES=['MA','HE','EX','SE']
BINS=['tiny','small','medium','large']
PARTS=['rim','disc','macula','repair','vessel_only','near','rest']
EXTRA=['all','all_disc','all_macula','all_vessel','all_repair','vascular','dim','bright','mid']
def write51(name,rows):
    with (R51/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
def groups51(rid,a,path):
    f=a['fov']
    z=zones45(rid)
    ones=np.zeros_like(f)
    def expand(v):
        t=ones.copy()
        t[f]=v
        return t
    allv=expand(z['vessel'])
    repair=expand(z['repair'])
    v=allv|repair
    disc=expand(z['disc'])
    mac=f&(fb.sg.dt.FV<45)
    rim=expand(z['rim'])
    vascular=(cv2.distanceTransform(np.uint8(~v),cv2.DIST_L2,5)<=3)&f
    # Low-frequency green channel before color normalization or vessel filling.
    with Image.open(path) as im:
        rgb=np.asarray(im.convert('RGB').transform((f.shape[1],f.shape[0]),Image.Transform.AFFINE,tuple(np.linalg.inv(a['matrix'])[:2].ravel()),resample=Image.Resampling.BILINEAR))
    blur=lambda t:cv2.GaussianBlur(t,(0,0),12)
    light=blur(rgb[:,:,1].astype('f')*f)/np.maximum(.001,blur(f.astype('f')))
    lo,hi=np.quantile(light[f],[.1,.9])
    codes=np.zeros(f.shape,np.uint8)
    for i,mask in enumerate([rim,disc,mac,repair,allv,vascular,f],1):codes[(codes==0)&mask]=i
    assert np.array_equal(codes!=0,f)
    groups={k:codes[f]==j for j,k in enumerate(PARTS,1)}
    groups.update(all=f[f],all_disc=disc[f],all_macula=mac[f],all_vessel=allv[f],all_repair=repair[f],
        vascular=vascular[f],dim=light[f]<=lo,bright=light[f]>=hi,mid=(light[f]>lo)&(light[f]<hi))
    return codes,groups
def warp51(code,shape,a):
    return np.asarray(Image.fromarray(code).transform(shape,Image.Transform.AFFINE,
        tuple(a['matrix'][:2].ravel()),resample=Image.Resampling.NEAREST))
def counts51(y,v,z):
    return dict(area=int(z.sum()),gt=int((z&y).sum()),fp=int((z&v&~y).sum()),fn=int((z&y&~v).sum()))
def masks51(r):
    row=r if r['role']=='fresh' else fx.prior.dd[r['image_id']]
    for k in TYPES:
        path=row['annotations'][k]
        if row.get('annotation_info',{}).get(k,{}).get('sha256'):assert sha(path)==row['annotation_info'][k]['sha256']
        with Image.open(path) as im:yield k,np.asarray(im.convert('L'))>0
def bin51(a):return BINS[int(np.searchsorted([3,8,20],a,side='left'))]
def objects51(mask,other,code,k,meta):
    # Label before field clipping, just as in stage 4.5. Preserve the original area for the size bin.
    n,lab,stat,_=cv2.connectedComponentsWithStats(np.uint8(mask),connectivity=8)
    if n<2:return []
    loc=np.nonzero(mask&(code>0))
    ids=lab[loc]
    size=np.bincount(ids,minlength=n)
    counts=np.bincount(ids[other[loc]],minlength=n)
    zones=np.bincount(ids.astype(np.int64)*8+code[loc],minlength=n*8).reshape(n,8)
    majority=zones[:,1:].argmax(1)
    regions=[]
    for idx in np.flatnonzero(size):
        x,y,w,h,s=map(int,stat[idx])
        equiv=float(2*np.sqrt(s/np.pi)*960/max(mask.shape))
        a,b=int(size[idx]),int(counts[idx])
        regions.append(dict(**meta,kind=k,index=int(idx),x=x,y=y,w=w,h=h,original=s,visible=a,hit=b,
            zero=int(b==0),under25=int(4*b<a),zone=PARTS[majority[idx]],diameter960=equiv,scale=bin51(equiv)))
    return regions
def measure51(r,prevrow,prior,normal):
    rid=r['image_id']
    assert sha(r['image_path'])==r['sha256']
    role=r['role']
    meta=dict(id=rid,role=role)
    a,y,labels,refs,s=read45(r)
    v=s[KEYS45.index('ED')]>804
    ref=prevrow[rid]['stats']['ED']
    assert stat45(y,labels,v,a['fov'],zones45(rid))==ref
    codes,groups=groups51(rid,a,r['image_path'])
    aligned={k:counts51(y,v,z) for k,z in groups.items()}
    bytype={k:dict(gt=int(labels[k].sum()),fn=int((labels[k]&~v).sum())) for k in labels}
    typezones={k:{j:[int((labels[k]&z).sum()),int((labels[k]&z&~v).sum())] for j,z in groups.items()} for k in labels}
    p=N51/(rid+'.png')
    assert get(p.with_suffix('.json'))['mask']==sha(p)
    with Image.open(p) as im:pred=np.asarray(im)>0
    code=warp51(codes,pred.shape[::-1],a)
    f=code>0
    assert not pred[~f].any()
    truth=np.zeros_like(pred)
    lesions=[]
    if role!='round_holdout':
        for k,raw in masks51(r):
            assert raw.shape==pred.shape
            truth|=raw
            lesions+=objects51(raw,pred,code,k,meta)
        truth&=f
        tiny=[b for b in lesions if b['kind']=='MA' and b['scale']=='tiny']
        if tiny:
            t=prior[rid]
            assert len(tiny)==t['n'] and sum(b['visible'] for b in tiny)==t['pixels']
            assert t['stats']['ED']==dict(any_hit=sum(1-b['zero'] for b in tiny),covered25=sum(1-b['under25'] for b in tiny),pixels=sum(b['hit'] for b in tiny))
        else:assert rid not in prior
    predictions=objects51(pred,truth,code,'prediction',meta)
    if role=='round_holdout':
        s0=normal[rid]['stats']['ED']
        assert len(predictions)==s0['components'] and float(pred.sum()/f.sum())==s0['area']
    native={k:counts51(truth,pred,code==j) for j,k in enumerate(PARTS,1)}
    native['all']=counts51(truth,pred,f)
    # Union accounting avoids double-counting overlapping classes when splitting misses.
    if role!='round_holdout':
        whole=objects51(truth,pred,code,'union',meta)
        miss=sum(q['visible'] for q in whole if q['zero'])
    else:miss=0
    fpwhole=sum(q['visible'] for q in predictions if q['zero'])
    for item in (aligned,native):
        assert all(sum(item[k][m] for k in PARTS)==item['all'][m] for m in item['all'])
    assert sum(b['visible']-b['hit'] for b in predictions)==native['all']['fp']
    row=dict(**meta,aligned=aligned,native=native,bytype=bytype,typezones=typezones,fp_whole=fpwhole,fn_whole=miss,
        components=len(predictions),zero_pred=sum(b['zero'] for b in predictions))
    return row,lesions,predictions
def run51():
    fx.prior.init()
    config51()
    assert len(get(R51/'replay.json'))==116
    prevrow={r['id']:r for r in get(R45/'per_photo.json')}
    prior={r['id']:r for r in get(R45/'micro.json')['rows']}
    normal={r['id']:r for r in get(R45/'normal.json')['rows']}
    start=time.monotonic()
    rows=[];lesions=[];preds=[]
    with ThreadPoolExecutor(3) as pool:
        for i,(row,ls,ps) in enumerate(pool.map(lambda r:measure51(r,prevrow,prior,normal),cases51()),1):
            rows.append(row);lesions.extend(ls);preds.extend(ps)
            if i==1 or i%10==0:print(i,len(lesions),len(preds),round(time.monotonic()-start,1))
    save(R51/'photos.json',rows)
    save(R51/'lesions.json',lesions)
    save(R51/'predictions.json',preds)
    write51('lesions.csv',lesions)
    write51('predictions.csv',preds)
    write51('zones.csv',[dict(id=r['id'],role=r['role'],grid=mode,zone=k,**v) for r in rows for mode in ['aligned','native'] for k,v in r[mode].items()])
    print('done',len(rows),len(lesions),len(preds))
if __name__=='__main__':run51()
