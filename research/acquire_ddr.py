from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,subprocess
H=Path(__file__).resolve().parent
def get(p):return json.loads((H.parent/p).read_text(encoding='utf8'))
D='lesion_region_fusion_20261213/'
files={x['path']:x for v in get(D+'remote_listings.json').values() for x in v}
rows=get('unet_stage4/download.json')['rows']+get(D+'download_plan.json')['rows']
seen={r.get('group',r.get('filename_group')) for r in rows}
def key(s):return hashlib.sha256(('closure57|'+s).encode()).hexdigest()
plan=[]
for p in sorted((p for p in files if p.startswith('lesion_segmentation/images/val/')), key=key):
    stem=Path(p).stem
    group=stem.rsplit('-',1)[0]
    if group in seen:continue
    masks={k:f'lesion_segmentation/annotations/val/{k}/{stem}.tif' for k in ['MA','HE','EX','SE']}
    if not all(x in files for x in masks.values()):continue
    plan.append(dict(image_id='DDR_'+stem,group=group,image_path=p,annotations=masks))
    seen.add(group)
    if len(plan)==20:break
assert len(plan)==20
planpath=H/'ddr_plan.json'
if planpath.exists():assert get(planpath)==plan
else:planpath.write_text(json.dumps(plan,indent=1))
def fetch(p):
    target=H/'new'/p
    target.parent.mkdir(exist_ok=True,parents=True)
    e=files[p]
    def ok():
        if not target.is_file() or target.stat().st_size!=e['size']:return False
        b=target.read_bytes()
        if 'lfs' in e:return hashlib.sha256(b).hexdigest()==e['lfs']['oid']
        return hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==e['oid']
    if ok():return True
    url='https://hf-mirror.com/datasets/ctmedtech/DDR-dataset/resolve/50541319cfcdc963e3edc8b15508bc822d6b3ab5/'+p
    import time
    for i in range(2):
        time.sleep(2 if i==0 else 30)
        subprocess.run(['curl.exe','-fsSL','--max-time','48','-o',str(target),url])
        if ok():return True
    print('Failed',p,flush=True)
    return False
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        result=list(pool.map(fetch,[p for r in plan for p in [r['image_path'],*r['annotations'].values()]]))
    print('verified',sum(result),len(result))
    assert all(result)
    (H/'ddr_ready.txt').write_text('verified 100 files')

