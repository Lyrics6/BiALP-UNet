"""Evaluate 5.6 on 60 preselected TJDR train photos at native resolution."""
from pathlib import Path
import csv,json,math,hashlib,time,sys
import cv2,numpy as np
from PIL import Image
H=Path(__file__).resolve().parent
ROOT=H.parents[1]
SRC=ROOT/'large_lesion_study/tjdr'
KIND={1:'EX',2:'HE',3:'MA',4:'SE'}
cv2.setNumThreads(1)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def load_csv(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def binary(p):
    with Image.open(p) as im:a=np.asarray(im.convert('L'))
    assert np.all((a==0)|(a==255))
    return a>0
def json_save(p,doc):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def evaluate(row,prior):
    key=row['id']
    dest=H/'runs'/key
    done=read(dest/'done.json')
    for p,h in done['outputs'].items():assert sha(dest/p)==h
    meta=read(dest/'summary.json')
    assert meta['stable_digest']==done['config']==sha(ROOT/'stage5/stable56/stable.json')
    assert meta['primary']=='balanced_ML' and meta['version']=='5.6'
    assert meta['source']==done['source']==row['sha256']==sha(ROOT/row['image'])
    assert sha(ROOT/row['annotation'])==row['mask_sha256']
    with Image.open(ROOT/row['annotation']) as im:
        assert im.mode=='P'
        a=np.array(im)
    masks=[binary(dest/(m+'_native.png')) for m in ['AC','limit','stable']]
    ac,limit,p=masks
    f=binary(dest/'field.png')
    assert p.shape==a.shape==f.shape==(int(row['height']),int(row['width']))
    assert not (ac&~limit).any() and not (limit&~p).any() and not (p&~f).any()
    gt=a!=0
    T=int(gt.sum());A=int(p.sum());hit=int(p[gt].sum())
    assert A==meta['native']['pixels'] and T>0 and a.max()<=4
    out=dict(id=key,width=p.shape[1],height=p.shape[0],gt=T,pred=A,tp=hit,fp=A-hit,fn=T-hit,
             dice=2*hit/(A+T),precision=hit/max(A,1),recall=hit/T,gt_outside_field=int((gt&~f).sum()),
             field_px=int(f.sum()),mask_sha256=done['outputs']['stable_native.png'],review='|'.join(meta['review']))
    blocks=[]
    for code,k in KIND.items():
        region=a==code
        out[k+'_gt']=int(region.sum())
        out[k+'_tp']=int(p[region].sum())
        if k not in ('HE','SE'):continue
        n,lab,stats,_=cv2.connectedComponentsWithStats(region.astype(np.uint8),connectivity=8)
        ids=np.flatnonzero(stats[:,4]>math.pi*(25*max(a.shape)/960)**2)
        for j in ids[ids!=0]:
            x,y,w,h,area=map(int,stats[j])
            diam=2*math.sqrt(area/math.pi)*960/max(a.shape)
            b=prior[(key,k,int(j))]
            assert [int(b[z]) for z in ['x','y','width','height','area']]==[x,y,w,h,area] and abs(float(b['diameter960'])-diam)<.0001
            rect=np.s_[y:y+h,x:x+w]
            core=lab[rect]==j
            assert core.sum()==area
            h0,h1,h2,inside=(int(mask[rect][core].sum()) for mask in [ac,limit,p,f])
            diff=float(b['abs_green_diff'])
            blocks.append(dict(id=key,kind=k,index=int(j),diameter960=float(b['diameter960']),area=area,hit=h2,
               miss_px=area-h2,coverage=h2/area,missed=int(h2==0),ge25=int(4*h2>=area),ge50=int(2*h2>=area),
               ac_hit=h0,limit_hit=h1,inside_field=inside,outside_field=area-inside,
               abs_green_diff=diff,low6=int(diff<=6),ge7023=int(b['ge7023']),
               x=x,y=y,width=w,height=h,long_side=max(a.shape)))
        del lab
        assert sum(b['kind']==k for b in blocks)==int(row[k+'_gt50'])
    assert sum(out[k+'_tp'] for k in KIND.values())==hit
    assert sum(out[k+'_gt'] for k in KIND.values())==T
    return dict(photo=out,blocks=blocks,source=sha(dest/'done.json'),evaluator=sha(Path(__file__)))

def component_stats(v):
    if not v:return None
    def total(k):return sum(r[k] for r in v)
    area=total('area')
    ratio=[b['coverage'] for b in v]
    weights=[b['area']/b['long_side']**2 for b in v]
    return dict(photos=len(set(r['id'] for r in v)),n=len(v),missed=total('missed'),touched=len(v)-total('missed'),
        tiny_overlap=sum(0<r['coverage']<.1 for r in v),ge10=sum(10*r['hit']>=r['area'] for r in v),
        ge25=total('ge25'),ge50=total('ge50'),ge75=sum(r['coverage']>=.75 for r in v),
        coverage=total('hit')/area,median=float(np.median(ratio)),mean=float(np.mean(ratio)),
        normalized_coverage=float(np.average(ratio,weights=weights)),area=area,hit=total('hit'),miss_px=total('miss_px'),
        missed_whole_px=sum(b['area'] for b in v if b['missed']),outside_field=total('outside_field'),
        ac_coverage=total('ac_hit')/area,limit_coverage=total('limit_hit')/area)
def summary(rows,blocks):
    def total(k):return sum(r[k] for r in rows)
    result=dict(photos=len(rows),zero_overlap=sum(r['tp']==0 for r in rows),
        review=sum(bool(r['review']) for r in rows),**{k:float(np.mean([r[k] for r in rows])) for k in ['dice','recall','precision']},
        tp=total('tp'),fn=total('fn'),fp=total('fp'),micro_recall=total('tp')/total('gt'),
        all_large=component_stats(blocks),large_fn_share=sum(b['miss_px'] for b in blocks)/total('fn'))
    for k in KIND.values():
        if total(k+'_gt'):
            result[k+'_all_sizes']=dict(photos=sum(r[k+'_gt']>0 for r in rows),area=total(k+'_gt'),hit=total(k+'_tp'),coverage=total(k+'_tp')/total(k+'_gt'))
    for k in ('HE','SE'):
        group=[b for b in blocks if b['kind']==k]
        result[k]={tag:component_stats([b for b in group if cond(b)]) for tag,cond in [
           ('large',lambda b:True),('low6',lambda b:b['low6']),('above6',lambda b:not b['low6']),
           ('ge7023',lambda b:b['ge7023']),('gt100',lambda b:b['diameter960']>100),
           ('2048',lambda b:b['long_side']==2048),('3912',lambda b:b['long_side']==3912)]}
    return result

def main():
    labels=load_csv(SRC/'pairs60.csv')
    prior={(r['id'],r['kind'],int(r['index'])):r for r in load_csv(SRC/'components60.csv')}
    assert len(labels)==60 and len(prior)==100
    folder=H/'eval'
    folder.mkdir(exist_ok=True)
    results={}
    last=time.monotonic()
    while True:
        for row in labels:
            key=row['id']
            ready=H/'runs'/key/'done.json'
            if key in results or not ready.is_file():continue
            output=folder/(key+'.json')
            old=read(output) if output.exists() else {}
            if '--force' not in sys.argv and old.get('evaluator')==sha(Path(__file__)) and old['source']==sha(ready):res=old
            else:
                res=evaluate(row,prior)
                json_save(output,res)
            results[key]=res
            last=time.monotonic()
            print(len(results),key,round(res['photo']['dice'],4),flush=True)
        if results:
            photos=[results[k]['photo'] for k in sorted(results)]
            blocks=[b for k in sorted(results) for b in results[k]['blocks']]
            stats=summary(photos,blocks)
            if len(results)==60:
                assert {(r['id'],r['kind'],r['index']) for r in blocks}==set(prior)
                assert len(blocks)==100 and stats['HE']['large']['n']==71 and stats['SE']['large']['n']==29
                write_csv(H/'photos.csv',photos)
                write_csv(H/'lesions.csv',blocks)
                json_save(H/'summary.json',stats)
                print('Finished',stats['dice'],stats['HE']['large'],stats['SE']['large'])
                return
            json_save(H/'progress.json',stats)
        if '--watch' not in sys.argv or time.monotonic()-last>600:break
        time.sleep(8)
    print('Incomplete',len(results))
if __name__=='__main__':main()
