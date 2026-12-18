"""Additional DDR training cases and fresh validation cases. Use the existing pinned listing."""
import json,hashlib,time,sys,os
from pathlib import Path
from urllib.request import urlopen,Request
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
H=Path(__file__).resolve().parent
DD=H.parent/'lesion_region_fusion_20261213'
CODES=['MA','HE','EX','SE']
def get(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def lock(p,x):
    if p.exists():assert get(p)==x,p
    else:save(p,x)
def plan():
    old=get(DD/'download_plan.json')
    assert old['repo']=='ctmedtech/DDR-dataset' and old['revision']=='50541319cfcdc963e3edc8b15508bc822d6b3ab5'
    files={e['path']:e for v in get(DD/'remote_listings.json').values() for e in v}
    seen={r['filename_group'] for r in old['rows']}
    items=[]
    for split,role,limit in [('val','fresh',44),('train','fit',303)]:
        ordered=sorted((p for p in files if p.startswith('lesion_segmentation/images/'+split+'/')),key=lambda p:hashlib.sha256(('four|'+p).encode()).hexdigest())
        count=0
        for p in ordered:
            stem=Path(p).stem
            g=stem.rsplit('-',1)[0] if '-' in stem else stem
            if g in seen:continue
            paths=[p]+[f'lesion_segmentation/annotations/{split}/{k}/{stem}.tif' for k in CODES]
            if not all(a in files for a in paths):continue
            seen.add(g)
            items.append(dict(id='DDR_'+stem,group=g,role=role,paths=paths))
            count+=1
            if count==limit:break
    cfg=dict(rows=items,revision=old['revision'],repo=old['repo'],source=old['source'],license=old['license'],
             previous=sha(DD/'protocol.json'),list_hash=sha(DD/'remote_listings.json'))
    lock(H/'download.json',cfg)
    return cfg,files
def download(item):
    p,entry=item
    out=H/'data'/p
    def valid(b):
        if len(b)!=entry['size']:return False
        if 'lfs' in entry:return hashlib.sha256(b).hexdigest()==entry['lfs']['oid']
        return hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==entry['oid']
    if out.exists() and valid(out.read_bytes()):return True
    url='https://huggingface.co/datasets/ctmedtech/DDR-dataset/resolve/50541319cfcdc963e3edc8b15508bc822d6b3ab5/'+quote(p)
    for attempt in range(4):
        try:
            with urlopen(Request(url,headers={'User-Agent':'coursework-ddr/1.0'}),timeout=32) as response:b=response.read()
            assert valid(b),p
            out.parent.mkdir(parents=True,exist_ok=True)
            tmp=out.with_suffix(out.suffix+'.partial')
            tmp.write_bytes(b)
            tmp.replace(out)
            return True
        except Exception as e:
            if attempt==3 or '--test' in sys.argv:print('Failed',p,str(e)[:150],flush=True);return False
            time.sleep(1+attempt*3)
if __name__=='__main__':
    cfg,files=plan()
    targets=[(p,files[p]) for r in cfg['rows'] for p in r['paths']]
    print('planned',len(cfg['rows']),len(targets),sum(e['size'] for p,e in targets))
    if '--test' in sys.argv:targets=targets[:5]
    with ThreadPoolExecutor(10) as pool:
        flags=[]
        for i,ok in enumerate(pool.map(download,targets),1):
            flags.append(ok)
            if i%100==0:print('Downloaded',i,sum(flags),flush=True)
    print('verified',sum(flags),'of',len(targets))
    if not all(flags):sys.exit(1)
