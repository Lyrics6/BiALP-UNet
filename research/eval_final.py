from plan import *
import math
cv2.setNumThreads(2)
P=H/'Retina56'/'report'
P.mkdir(exist_ok=True)
TYPES=['MA','HE','EX','SE']
def readcsv(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def put(name,rows):
    with (P/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def load(p):
    with Image.open(p) as im:return np.array(im.convert('L'))>0
def cases():
    known={r['segmentation_image']:r['nearest_id'] for r in get('extension_restart_20261211/data_sources/segmentation_verified_content_matches.json')}
    folder=Path('extension_restart_20261211/data_sources/A. Segmentation')
    for r in prior('lesion_extension/heldout_manifest_v2'):
        if r['role']!='lesion_test':continue
        s=Path(r['image_path']).stem
        files={p.stem.split('_')[-1]:str(p) for p in folder.rglob(s+'_*.tif')}
        assert {'EX','MA','HE'}<=set(files)
        yield 'IDRiD',dict(r,annotations=files,match=known.get(s,''))
    for typ in ['ddr','normal','stress']:
        for r in get(H/(typ+'.json')):yield typ,r
    for r in prior('unet_stage4/protocol')+prior('lesion_region_fusion_20261213/manifest'):
        if r['role'] in ['fresh','lesion_confirm']:yield 'review',r
def truth(r,shape):
    y=np.zeros(shape,bool)
    masks={}
    for k in TYPES:
        if k not in r['annotations']:continue
        m=load(r['annotations'][k])
        assert m.shape==shape
        masks[k]=m
        y|=m
    return y,masks
def stat(m,y):
    t=int((m&y).sum());s=int(m.sum());n=int(y.sum())
    return dict(tp=t,fp=s-t,fn=n-t,dice=2*t/max(s+n,1),precision=t/max(s,1),recall=t/max(n,1))
def evaluate(group,r):
    name=r['image_id']
    d=H/'runs'/name
    root=Path('stage5/stable56/masks/native')
    p=root/(name+'.png') if group=='review' else d/'stable_native.png'
    info=dict(group=group,id=name,sha256=r['sha256'],mask=digest(p),match=r.get('match',''),texture=r.get('texture_match',''))
    assert digest(r['image_path'])==r['sha256']
    if group!='review':
        meta=get(d/'summary.json')
        assert meta['primary']=='balanced_ML' and meta['source']==r['sha256'] and meta['stable_digest']==digest('stage5/stable56/stable.json')
        info.update(seconds=round(get(d/'timing.json')['seconds'],2),review='|'.join(meta['review']))
    m=load(p)
    if group=='normal':
        f=load(d/'field.png')
        assert not (m&~f).any()
        info.update(field=int(f.sum()),predicted=int(m.sum()),fraction=float(m.sum()/f.sum()),regions=cv2.connectedComponents(m.astype('uint8'))[0]-1)
        return info,[]
    y,masks=truth(r,m.shape)
    info.update(stat(m,y))
    if group!='review':
        base=load(d/'limit_native.png')
        assert not (base&~m).any()
        info['dice54']=stat(base,y)['dice']
    pieces=[]
    info['GT']=int(y.sum())
    for k in TYPES:
        if k not in masks:continue
        a=masks[k]
        if not a.any():continue
        info[k]=float(m[a].mean())
        n,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(a),connectivity=8)
        hits=np.bincount(labels[m&a],minlength=n)
        for j in range(1,n):
            x0,y0,w,h,area=map(int,stats[j]);di=2*math.sqrt(area/math.pi)*960/max(m.shape)
            pieces.append(dict(group=group,id=name,kind=k,index=j,area=area,hit=int(hits[j]),diameter960=round(di,5),x=x0,y=y0,width=w,height=h))
        del labels
    return info,pieces
def mean(rows,k):return float(np.mean([r[k] for r in rows if k in r]))
def ci(values):
    a=np.array(values);v=np.random.default_rng(5614).choice(a,(10000,len(a))).mean(1)
    return list(np.quantile(v,[.025,.975]))
def summarize(rows,objects):
    result={}
    for group in ['review','ddr','IDRiD','stress','normal']:
        group_rows=[r for r in rows if r['group']==group]
        if not group_rows:continue
        data=result[group]=dict(n=len(group_rows))
        if group=='normal':
            data.update(mean=mean(group_rows,'fraction'),median=float(np.median([r['fraction'] for r in group_rows])),maximum=max(r['fraction'] for r in group_rows),components=mean(group_rows,'regions'),nonzero=sum(r['predicted']>0 for r in group_rows),ci=ci([r['fraction'] for r in group_rows]))
            continue
        data.update({k:mean(group_rows,k) for k in ['dice','precision','recall',*TYPES] if any(k in r for r in group_rows)})
        data['ci']=ci([r['dice'] for r in group_rows])
        data['zero']=sum(r['tp']==0 for r in group_rows)
        if group!='review':
            data['dice54']=mean(group_rows,'dice54')
            data['gain_ci']=ci([r['dice']-r['dice54'] for r in group_rows])
        if group=='IDRiD':
            data['matches']=[(len(v),mean(v,'dice')) for v in [[r for r in group_rows if r['match']],[r for r in group_rows if not r['match']]]]
        if group=='stress':
            pairs={r['id']:r for r in rows if r['group']=='ddr'}
            ref=[pairs[r['id'][5:]] for r in group_rows]
            data.update(clean=mean(ref,'dice'),drop=sum(q['dice']>r['dice'] for q,r in zip(ref,group_rows)))
        data['total_coverage']=sum(r['tp'] for r in group_rows)/sum(r['GT'] for r in group_rows)
        data['objects']={}
        for t in TYPES:
            for cutoff in [0,50,100]:
                a=[e for e in objects if e['group']==group and e['kind']==t and e['diameter960']>cutoff]
                if not a:continue
                total=sum(e['area'] for e in a)
                data['objects'][t+str(cutoff)]=dict(count=len(a),photos=len(set(e['id'] for e in a)),miss=sum(e['hit']==0 for e in a),coverage=sum(e['hit'] for e in a)/total,miss_pixels=sum(e['area']-e['hit'] for e in a))
    return result
if __name__=='__main__':
    rows=[];pieces=[]
    for g,r in cases():
        if g!='review' and not (H/'runs'/r['image_id']/'timing.json').is_file():
            if '--partial' in sys.argv:continue
            raise RuntimeError(r['image_id'])
        a,b=evaluate(g,r)
        rows.append(a);pieces.extend(b)
        if len(rows)%10==0:print(len(rows),flush=True)
    summary=summarize(rows,pieces)
    if '--partial' not in sys.argv:
        assert [summary[g]['n'] for g in ['review','ddr','IDRiD','stress','normal']]==[84,20,27,6,16]
        assert len(set(r['sha256'] for r in rows))==len(rows)
        put('photos.csv',rows);put('components.csv',pieces)
        (P/'metrics.json').write_text(json.dumps(summary,indent=2))
    else:(H/'partial.json').write_text(json.dumps(summary,indent=2))
    print({k:(v['n'],v.get('dice',v.get('mean'))) for k,v in summary.items()})
