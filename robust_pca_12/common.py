from pathlib import Path
import os,sys,json,hashlib,csv
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='2'
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
BASIC=PROJECT/'basic_v6'
DD=PROJECT/'lesion_region_fusion_20261213'
EXT=PROJECT/'lesion_extension'
PILOT=PROJECT/'lesion_fov_demo'
CENTERS=PROJECT/'retina_centers/results/submission_centers_v1/predictions.csv'
sys.path[:0]=[str(BASIC),str(BASIC/'centers'),str(DD),str(EXT),str(PILOT)]
import numpy as np
def get(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,doc):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)
def lock(path,doc):
    if path.exists():
        if get(path)!=doc: raise ValueError('Protocol changed: '+str(path))
    else: save(path,doc)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def teacher():
    with CENTERS.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def jobs():
    out=[]
    for p,folder in [(EXT/'active_manifest_v2.json',EXT/'prepared_v6'),(EXT/'heldout_manifest_v2.json',EXT/'prepared_holdout'),(DD/'protocol.json',DD/'prepared_v6')]:
        for a in get(p)['rows']:
            role=a['role']
            if role not in ['normal_calibration','lesion_dev','lesion_confirm'] and not (role=='round_holdout' and a['label']==0): continue
            r={k:a[k] for k in ['image_id','image_path','sha256','source_dataset','role']}
            r.update(prepared_root=str(folder),preparation_manifest=str(a.get('preparation_manifest',p)))
            out.append(r)
    assert len(out)==216 and len({r['sha256'] for r in out})==216
    return out
def load_stage(r):
    src=Path(r['prepared_root'])/r['image_id']
    meta=get(src/'metadata.json')
    assert meta['source_sha256']==r['sha256'] and meta['input_manifest_sha256']==sha(r['preparation_manifest'])
    assert meta['basic_manifest_sha256']==sha(BASIC/'frozen_manifest.json') and meta['stages_sha256']==sha(src/'stages.npz')
    with np.load(src/'stages.npz') as z:
        return {k:z[k] for k in z.files}
TARGET=np.array(get(BASIC/'reference/config.json')['canvas_centers_xy'])
