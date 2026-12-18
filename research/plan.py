from pathlib import Path
import sys,json,csv,hashlib,os
import numpy as np,cv2
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
ROOT=H.parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'lesion_region_fusion_20261213'))
from build_protocol import fingerprint,texture_similarity
def get(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lock(p,o):
    if p.exists():assert get(p)==o
    else:p.write_text(json.dumps(o,ensure_ascii=False,indent=1),encoding='utf8')
def score(s):return hashlib.sha256(('closure57|'+s).encode()).hexdigest()
def prior(p):return get(p+'.json')['rows']
def main():
    ddr=prior('unet_stage4/protocol')+prior('lesion_region_fusion_20261213/manifest')
    hist=prior('lesion_extension/protocol_v2')+prior('lesion_extension/protocol')
    older={r['sha256']:r['role'] for r in prior('extension_train_20261212/train_manifest')}
    old={r['sha256'] for r in hist+ddr}
    roles=get('basic_v6/runtime/he_v6/split.json')
    old.update(r['sha256'] for t in ['train','validation'] for r in roles[t] if 'sha256' in r)
    print('DDRs',len(ddr),'prior',len(old))
    refs=get('lesion_region_fusion_20261213/prior_photo_fingerprints.json')
    with ThreadPoolExecutor(5) as pool:refs.extend(pool.map(fingerprint,[Path(r['image_path']) for r in ddr]))
    seen=set()
    def check(p,name):
        fp=fingerprint(p)
        sha=fp['sha256']
        if sha in old or sha in seen:return None
        best=0
        for ref in refs:
            if Path(ref['path'])==p:continue
            if sha==ref['sha256']:return None
            if min((int(h,2)^int(ref['phash'][0],2)).bit_count() for h in fp['phash'])<=6:
                best=max(best,texture_similarity(p,ref['path']))
        print(name,round(best,3))
        if best>=.85:return None
        seen.add(sha)
        refs.append(fp)
        return dict(image_id=name,image_path=str(p),sha256=sha,texture_match=best,history=older.get(sha))
    rf=(ROOT/'retina_centers/data/external/rfmid')
    with (rf/'labels/RFMiD_Testing_Labels.csv').open(encoding='utf-8-sig') as stream:
        candidates=sorted([r['ID'] for r in csv.DictReader(stream) if r['Disease_Risk']=='0'],key=score)
    normals=[]
    for i in candidates:
        p=rf/'images/test'/f'{i}.png'
        if older.get(digest(p))!='rfmid_normal_pool':continue
        row=check(p,'normal_'+i)
        if row:normals.append(row)
        if len(normals)==16:break
    assert len(normals)==16
    lock(H/'normal.json',normals)
    if (H/'ddr_ready.txt').is_file():
        clean=[]
        for r in get(H/'ddr_plan.json'):
            rec=check(H/'new'/r['image_path'],r['image_id'])
            if rec:
                rec.update(annotations={k:str(H/'new'/v) for k,v in r['annotations'].items()})
                clean.append(rec)
        lock(H/'ddr.json',clean)
        stress=[]
        for r in clean[:6]:
            with Image.open(r['image_path']) as im:rgb=np.array(im.convert('RGB'))
            blurred=cv2.GaussianBlur(rgb,(0,0),max(rgb.shape)/960*1.8)
            dst=H/'degraded'/(r['image_id']+'.jpg')
            dst.parent.mkdir(exist_ok=True)
            Image.fromarray(blurred).save(dst,quality=52,subsampling=2)
            stress.append(dict(r,image_id='blur_'+r['image_id'],image_path=str(dst),sha256=digest(dst)))
        lock(H/'stress.json',stress)
        print('new DDR',len(clean))
if __name__=='__main__':main()
