"""Prepare native masks and cache 16 bit planes of the decision for each evaluated pixel."""
from policy import *
import csv
from concurrent.futures import ThreadPoolExecutor
os.chdir(ROOT)
cv2.setNumThreads(1)
torch.set_num_threads(2)
U=D/'cache'
T=ROOT/'teacher65'
L=T/'展示结果'
F=D.parent/'experiments65'/'release'
Q=D.parent/'experiments64'
U.mkdir(exist_ok=True)
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def rows(f):return list(csv.DictReader(Path(f).read_text('utf-8-sig').splitlines()))
def write(f,rs):
    with (D/f).open('w',encoding='utf-8-sig',newline='') as fh:
        a=csv.DictWriter(fh,fieldnames=rs[0].keys());a.writeheader();a.writerows(rs)
def mask(f):
    with Image.open(f) as im:return np.array(im.convert('L'))>0
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
teachers=rows(L/'06_历史6.5基线.csv')
records=[dict(key=r['image'],role='IDRiD',fold=0,image='retina_centers/data/idrid/images/'+r['image']+'.jpg',digest=r['source'],label=r['label']) for r in teachers]+[r for r in read(Q/'records.json') if r['role']!='cal']
assert len(records)==len(set(r['digest'] for r in records))==227
def files(r):
    k=r['key'];group=r['role']
    if group=='IDRiD':
        path=T/'up'/k
        centers=read(path/'basic.json')['centers']
        return np.array(centers),T/'result'/k/'stage65_joint.png',path/'base56/stable_native.png',U/(k+'.npy')
    if 'idx' in r:
        p=Path('basic_fusion/rerun/prepared')/k/'stages.npz'
        if not p.exists():p=Path('unet_stage4/fresh')/k/'pca.npz'
        with np.load(p) as q:centers=q['centers']
        old=r['base']
    else:
        runs=Path('stage6/baseline61' if group=='TJ' else 'closure57')/'runs'/k
        meta=read(runs/'summary.json')
        assert meta['source']==r['digest']
        centers=meta['centers'];old=runs/'stable_native.png'
    return np.array(centers),(F/'joint' if group=='TJ' else U)/(k+'.png'),old,Q/'maps'/(k+'.npy')
def getheat(f):
    a=np.load(f)
    return a[0] if a.ndim==4 else a
def prep(r):
    k=r['key']
    centers,full,old,hp=files(r)
    raw=Path(r['image']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==r['digest']
    rgb=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy()
    similarity=thumbs@thumb(rgb)
    j=int(similarity.argmax())
    assert similarity[j]<.993,(k,similarity[j])
    l,t,rr,b,d=box(rgb.shape[:2],centers)
    od=segment(net,rgb,centers)
    base=mask(old)[t:b,l:rr]
    votes=np.zeros_like(od,dtype='uint16')
    for arm,m in removals(rgb.shape[:2],centers,od,getheat(hp),base):
        votes[m]|=1<<ARMS.index(arm)
    np.savez_compressed(U/(k+'.npz'),crop=[l,t,rr,b],cuts=votes,centers=centers)
    return dict(id=k,group=r['role'],fold=r['fold'],source=r['digest'],baseline=sha(full),nearest=training[j]['key'],similarity=round(float(similarity[j]),6),area=int(od.sum()),od_x=centers[0,0],od_y=centers[0,1],scale=d)
if __name__=='__main__':
    training=read(D/'training.json');thumbs=np.load(D/'thumbs.npy')
    assert not {r['digest'] for r in records}&{v['photo'] for v in training}
    net=network()
    with ThreadPoolExecutor(3) as pool:
        result=[]
        for i,z in enumerate(pool.map(prep,records),1):
            result.append(z)
            if i%30==0:print(i,'max similarity',max(a['similarity'] for a in result))
    write('predictions.csv',result)
    print('predictions',len(result),'empty disc',sum(a['area']==0 for a in result))
