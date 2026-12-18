from pathlib import Path
import sys,os,json,hashlib,time,gc,traceback,shutil
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'stage5/stable56'))
trace=set()
def watch(event,args):
    if event=='open' and isinstance(args[0],str) and 'w' not in (args[1] or ''):
        p=Path(os.path.abspath(args[0]))
        if p.is_relative_to(ROOT) and not set(p.parts).intersection({'.venv_heatmap','closure57','__pycache__'}):trace.add(p.relative_to(ROOT).as_posix())
sys.addaudithook(watch)
from run_image import run,torch
import run_image
from PIL import Image
import numpy as np
import cv2
cv2.setNumThreads(2)
torch.set_num_threads(3)
def get(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def batch(data):
    for r in data:
        name=r['image_id']
        img=Path(r['image_path'])
        d=HERE/'runs'/name
        if (d/'timing.json').is_file():
            assert get(d/'summary.json')['source']==r['sha256']
            continue
        assert digest(img)==r['sha256']
        start=time.perf_counter()
        try:
            ref=run_image.raw_fov45
            def capture(a,shape):
                field=ref(a,shape)
                d.mkdir(exist_ok=True,parents=True)
                Image.fromarray(field).save(d/'field.png')
                np.savez_compressed(d/'geometry.npz',matrix=a['matrix'],fov=a['fov'])
                return field
            run_image.raw_fov45=capture
            run(img,d,'cuda')
            assert get(d/'summary.json')['source']==r['sha256']
            (d/'timing.json').write_text(json.dumps({'seconds':time.perf_counter()-start}))
            for p in d.glob('*.png'):
                if p.name not in ('stable_native.png','stable_aligned.png','limit_native.png','field.png'):p.unlink()
        except Exception:
            traceback.print_exc()
            if not (HERE/'trace.json').exists():raise
        finally:
            run_image.raw_fov45=ref
            (HERE/('trace_'+name.split('_')[0]+'.json')).write_text(json.dumps(sorted(trace),indent=1,ensure_ascii=False),encoding='utf8')
            gc.collect()
            torch.cuda.empty_cache()
            print(name,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:
        rows=[r for r in get('lesion_extension/heldout_manifest_v2.json')['rows'] if r['role']=='lesion_test']
    else:rows=get(sys.argv[1])
    batch(rows)
