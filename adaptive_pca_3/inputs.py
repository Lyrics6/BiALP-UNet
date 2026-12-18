"""Read-only bridge to the selected base and the frozen quality controls."""
from pathlib import Path
import sys,os
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'basic_fusion'))
from upstream_adapter import verify_assets,MANIFEST
from pipeline import Renderer,from_views,load_model,choose,write_stage,BASE,HOME,STAGES,BASIC
from stages import prepared,aligned_quality,read_new,cases,threadpool_limits,RUN
from common import get,sha,lock,save,np,EXT,DD,TARGET,jobs
from quality import split,OD,FV,border,gauss,cv2
from PIL import Image
REF=get(STAGES/'quality_reference.json')
TRAIN=OUT/'train'
FIELDS=['fov','matrix','centers','normalized','filled','vessel_mask','repair_mask','hemorrhage_score']

def training():
    rows=[r for r in get(EXT/'active_manifest_v2.json')['rows'] if r['role']=='normal_fit']
    assert len(rows)==124 and all(r['label']==0 for r in rows)
    assert not {r['sha256'] for r in rows}&{r['sha256'] for r in cases()}
    return rows

def get_input(r):
    if r['role']=='normal_fit':
        path=TRAIN/r['image_id']
        meta=get(path/'metadata.json')
        assert meta['source_sha256']==r['sha256'] and meta['center_mode']=='full'
        assert meta['identity']==dict(protocol=sha(OUT/'training.json'),coordinates=sha(path/'decision.json'))
        assert meta['stages_sha256']==sha(path/'stages.npz')
        with np.load(path/'stages.npz') as z:a={k:z[k] for k in FIELDS}
        d=meta['center_decision']
    else:a,d=prepared(r,FIELDS)
    return a,aligned_quality(a,d,REF)
