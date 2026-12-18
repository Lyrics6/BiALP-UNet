"""Run the frozen single-image pipeline without using TJDR ground truth."""
from pathlib import Path
import os, sys, gc, csv, time, json, hashlib, shutil, tempfile, traceback
HOME=Path(__file__).resolve().parent
ROOT=HOME.parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'stage5/stable56'))
from run_image import run,torch
import run_image
from PIL import Image
import cv2
cv2.setNumThreads(2)
torch.set_num_threads(3)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def main():
    assert torch.cuda.is_available()
    stable=sha('stage5/stable56/stable.json')
    assert stable=='21d15380598da590177deca47b8d69a62ca1b7302de20adc91521f75e594fa33'
    for p,h in read('stage5/stable56/release_manifest.json').items():assert sha(p)==h,p
    for k in ('basic','pca'):
        for p,h in read('basic_fusion/runtime_manifest.json')[k].items():assert sha(p)==h,p
    with open('large_lesion_study/tjdr/pairs60.csv',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    rows.sort(key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
    assert len(set(r['sha256'] for r in rows))==len(rows)==60
    print('Verified release',stable,torch.cuda.get_device_name())
    jobs=HOME/'runs'
    jobs.mkdir(exist_ok=True)
    errors=[]
    for i,r in enumerate(rows,1):
        if len(sys.argv)>1 and (i-1)%int(sys.argv[1])!=int(sys.argv[2]):continue
        name=r['id']
        img=ROOT/'TJDR/train/image'/(name+'.png')
        assert img==ROOT/r['image'] and sha(img)==r['sha256']
        dest=jobs/name
        if (dest/'done.json').exists():
            done=read(dest/'done.json')
            assert done['source']==r['sha256'] and done['config']==stable
            for p,h in done['outputs'].items():assert sha(dest/p)==h
            continue
        start=time.perf_counter()
        ref=run_image.raw_fov45
        print(i,name,'start',flush=True)
        try:
            with tempfile.TemporaryDirectory(dir=HOME,prefix='work_'+name+'_') as d:
                folder=Path(d)
                def record(a,shape):
                    f=ref(a,shape)
                    Image.fromarray(f).save(folder/'field.png')
                    return f
                run_image.raw_fov45=record
                run(img,folder,'cuda')
                meta=read(folder/'summary.json')
                assert meta['source']==r['sha256'] and meta['primary']=='balanced_ML' and meta['stable_digest']==stable
                dest.mkdir(exist_ok=True)
                kept=['stable_native.png','field.png','limit_native.png','summary.json','AC_native.png','stable_aligned.png']
                for p in kept:shutil.copyfile(folder/p,dest/p)
                info=dict(source=r['sha256'],config=stable,seconds=round(time.perf_counter()-start,2),outputs={p:sha(dest/p) for p in kept})
                (dest/'done.json').write_text(json.dumps(info,indent=2),encoding='utf8')
                print(name,info['seconds'],'s peak MB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        except Exception:
            traceback.print_exc()
            errors.append(name)
            if len(errors)>=2:raise
        finally:
            run_image.raw_fov45=ref
            gc.collect()
            torch.cuda.empty_cache()
    assert not errors,errors
if __name__=='__main__':main()
