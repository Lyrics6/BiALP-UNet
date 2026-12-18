"""Fixed image folds and per-photo preprocessing. No population statistics are fitted."""
import os,cv2,csv,json,math,time,hashlib,random
import numpy as np
from PIL import Image
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
ROOT=H.parents[1];os.chdir(ROOT)
CACHE=H/'cache'
TJ=ROOT/'large_lesion_study/tjdr'
BASE=ROOT/'stage6/baseline61'
cv2.setNumThreads(1)
def get(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def table(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def dump(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def lock(p,obj):
    if p.exists():assert get(p)==obj,p
    else:dump(p,obj)
def write(p,rows):
    with open(p,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def decode(p,mode=cv2.IMREAD_COLOR):
    a=cv2.imdecode(np.fromfile(p,dtype=np.uint8),mode)
    assert a is not None,p
    return a
def folds(rows):
    rng=random.Random(62023)
    # Balance counts of large HE, SE, reference-size HE, low contrast and resolution.
    info=table(TJ/'components60.csv')
    names=[r['id'] for r in rows]
    feats=[]
    for r in rows:
        blocks=[b for b in info if b['id']==r['id']]
        feats.append([int(int(r['HE_gt50'])>0),int(int(r['SE_gt50'])>0),int(r['width']=='3912'),
            int(any(float(b['abs_green_diff'])<=6 and b['kind']=='HE' for b in blocks)),
            int(any(int(b['ge7023']) and b['kind']=='HE' for b in blocks)),
            int(r['HE_gt50']),int(r['SE_gt50'])])
    X=np.array(feats)
    assert len(names)==len(set(names))==60
    scale=np.array([5,6,3,7,5,.6,.6])
    def loss(z):return float(np.sum((z-X.sum(0)/5)**2*scale))
    ids=list(range(60));rng.shuffle(ids)
    sums=X[ids].reshape(5,12,-1).sum(1)
    for t in range(12000):
        a,b=rng.sample(range(60),2);i,j=a//12,b//12
        if i==j:continue
        new=sums.copy()
        delta=X[ids[b]]-X[ids[a]];new[i]+=delta;new[j]-=delta
        if loss(new)<=loss(sums):
            sums=new;ids[a],ids[b]=ids[b],ids[a]
    print('folds HEimg SEimg 3912 weak big HEblocks SEblocks',sums.tolist(),flush=True)
    return {names[k]:i//12+1 for i,k in enumerate(ids)}
def plan():
    tj=table(TJ/'pairs60.csv')
    fd=folds(tj)
    rows=[]
    for r in tj:
        rows.append(dict(key=r['id'],role='TJ',fold=fd[r['id']],image=r['image'],digest=r['sha256'],ann=r['annotation'],msha=r['mask_sha256']))
    for role,src in [('fit',get('unet_stage4/fit_all.json')['rows']),('cal',[r for r in get('lesion_region_fusion_20261213/manifest.json')['rows'] if r['role']=='lesion_dev']),('ddr',get('closure57/ddr.json')),('normal',get('closure57/normal.json'))]:
        for r in src:
            rows.append(dict(key=r['image_id'],role=role,fold=0,image=Path(r['image_path']).relative_to(ROOT).as_posix(),
                  digest=r['sha256'],ann={k:Path(v).relative_to(ROOT).as_posix() for k,v in r.get('annotations',{}).items()},
                  msha={k:v['sha256'] for k,v in r.get('annotation_info',{}).items()}))
    assert len({r['digest'] for r in rows})==len(rows)==475
    assert len({r['key'] for r in rows})==len(rows)
    assert not any('TJDR/test' in r['image'] for r in rows)
    lock(H/'split.json',rows)
    write(H/'folds.csv',[dict(id=r['key'],fold=r['fold']) for r in rows if r['role']=='TJ'])
    return rows

def features(rgb,side=512):
    h,w=rgb.shape[:2];s=side/max(w,h)
    ww,hh=round(w*s),round(h*s);ox,oy=(side-ww)//2,(side-hh)//2
    a=cv2.resize(rgb,(ww,hh),interpolation=cv2.INTER_AREA)
    field=(a[:,:,0]>22)&(a[:,:,1]>9)
    v=field.astype('f')
    ok=cv2.erode(np.uint8(field),np.ones((3,3),np.uint8))>0
    assert ok.sum()>1000
    color=a.astype('f')
    R,G,B=cv2.split(color)
    def relative(x,w,gain):
        avg=cv2.blur(x*v,(w,w))/np.maximum(cv2.blur(v,(w,w)),.08)
        return (x-avg)*gain
    z=[(c-c[ok].mean())*gain for c,gain in [(R,1.2),(G,1.6),(B,2)]]
    z+=[relative(G,9,6),relative(G,39,4),relative(G,111,3),relative(R,51,3),relative(G-R,61,3)]
    x=np.clip(np.stack(z,-1)+128,0,255).astype('uint8')
    x[~field]=128
    return x,ok,(ox,oy,ww,hh)
def mask_at(p):
    with Image.open(p) as im:return np.asarray(im.convert('L'))>0
def create(r):
    key=r['key'];file=CACHE/(key+'.npy')
    if file.exists() and (CACHE/(key+'.json')).exists():return get(CACHE/(key+'.json'))
    assert sha(r['image'])==r['digest'],key
    rgb=cv2.cvtColor(decode(r['image']),cv2.COLOR_BGR2RGB)
    h,w=rgb.shape[:2]
    x,ok,(l,t,ww,hh)=features(rgb)
    full=np.zeros((512,512,12),'uint8')
    full[:,:,:8]=128
    canvas=full[t:t+hh,l:l+ww]
    canvas[:,:,:8]=x;canvas[:,:,10]=ok
    meta=dict(key=key,shape=[h,w],box=[l,t,ww,hh],centers=[[],[]],large=[[],[]])
    if r['role']=='TJ':
        assert sha(r['ann'])==r['msha']
        with Image.open(r['ann']) as im:labels=np.array(im)
        assert labels.shape==(h,w) and labels.max()<=4
    if r['role'] in ['fit','TJ','cal']:
        for j,k in enumerate(['HE','SE','EX','MA']):
            if r['role']!='cal' and j>=2:continue
            if r['role']=='TJ':m=np.uint8(labels==(2 if k=='HE' else 4))
            else:
                path=r['ann'][k]
                assert sha(path)==r['msha'][k],path
                m=np.uint8(mask_at(path))
            assert m.shape==(h,w)
            small=cv2.resize(m.astype('f'),(ww,hh),interpolation=cv2.INTER_AREA)
            if r['role']=='cal':
                canvas[:,:,11]|=np.uint8(small>.05)
                continue
            canvas[:,:,8+j]=np.uint8(np.clip(small*320,0,255))
            if not m.any():continue
            n,_,stats,c=cv2.connectedComponentsWithStats(m,connectivity=8)
            for i in range(1,n):
                d=2*math.sqrt(stats[i,4]/math.pi)*960/max(w,h)
                if d<8:continue
                cx,cy=c[i]
                xy=[round(cx*ww/w+l),round(cy*hh/h+t)]
                meta['centers'][j].append(xy)
                if d>50:meta['large'][j].append(xy)
    np.save(file,full)
    dump(CACHE/(key+'.json'),meta)
    return meta
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    rs=plan();start=time.time()
    with ThreadPoolExecutor(4) as pool:
        meta=[]
        for i,z in enumerate(pool.map(create,rs),1):
            meta.append(z)
            if i%50==0:print(i,round(time.time()-start,2),flush=True)
    for role in ['fit','TJ']:
        print(role,[sum(len(b['large'][j]) for b,r in zip(meta,rs) if r['role']==role) for j in [0,1]])
    lock(H/'inputs.json',dict(split=sha(H/'split.json'),code=sha(Path(__file__)),meta=meta))
    print('ready')
