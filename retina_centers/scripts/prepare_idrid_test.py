"""Authenticate mirror training files, then quarantine official test images for evaluation."""
from pathlib import Path
from zipfile import ZipFile
from io import StringIO
import csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from prepare_external_palm import save
from retina_centers.detector import read_image
from retina_centers.neural_centers import estimate_field
from retina_centers.heatmap_geometry import letterbox,original_to_network

WORK=ROOT/'work/balanced_centers_v1';DATA=ROOT/'data/external/idrid_official_test'


def parse(z,name):
    rows=list(csv.reader(StringIO(z.read(name).decode('utf-8-sig'))))
    return {r[0].strip():np.array([float(r[1]),float(r[2])]) for r in rows[1:] if r and r[0].strip()}


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4)
    teacher=list(csv.DictReader((ROOT/'data/idrid/annotations.csv').open(encoding='utf-8-sig')))
    by_id={r['image_id']:r for r in teacher};archive=DATA/'C. Localization.zip'
    verified=json.loads((WORK/'idrid_download_verified.json').read_text(encoding='utf8'))
    assert hashlib.file_digest(archive.open('rb'),'md5').hexdigest()==verified['md5']
    bytes_teacher={};pixels_teacher={}
    for i,r in enumerate(teacher):
        path=ROOT/'data/idrid'/r['image_path'];bytes_teacher.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(),[]).append(r['image_id'])
        image=read_image(path);pixels_teacher.setdefault(hashlib.sha256(image.tobytes()).hexdigest(),[]).append(r['image_id'])
        if (i+1)%100==0:print('Teacher pixel hashes',i+1,'/413',flush=True)
    palm=json.loads((ROOT/'data/external/palm/annotations.json').read_text(encoding='utf8'))
    palm_pixels={r['decoded_sha256'] for r in palm}
    records=[];cache=[];excluded=[];seen={};matches=0;label_matches=0
    with ZipFile(archive) as z:
        names=z.namelist();csvs=[n for n in names if n.lower().endswith('.csv')]
        ods={};fvs={}
        for split in ['Training','Testing']:
            ods[split]=parse(z,next(n for n in csvs if 'Optic Disc' in n and split in n))
            fvs[split]=parse(z,next(n for n in csvs if 'Fovea' in n and split in n))
        train_imgs=[n for n in names if '/a. Training Set/' in n and n.endswith('.jpg')]
        assert len(train_imgs)==413
        for name in train_imgs:
            imgid=Path(name).stem;row=by_id[imgid];raw=z.read(name)
            matches+=hashlib.sha256(raw).hexdigest()==hashlib.sha256((ROOT/'data/idrid'/row['image_path']).read_bytes()).hexdigest()
            expected=np.array([[float(row['fovea_x']),float(row['fovea_y'])],[float(row['od_x']),float(row['od_y'])]])
            label_matches+=np.array_equal(np.array([fvs['Training'][imgid],ods['Training'][imgid]]),expected)
        assert matches==label_matches==413,(matches,label_matches)
        imgs=sorted(n for n in names if '/b. Testing Set/' in n and n.endswith('.jpg'));assert len(imgs)==103
        for name in imgs:
            raw=z.read(name);original=Path(name).stem;key=original.replace('IDRiD_','IDRiD_TEST_')
            digest=hashlib.sha256(raw).hexdigest();image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            pixelsha=hashlib.sha256(image.tobytes()).hexdigest();h,w=image.shape[:2]
            reason=None
            if digest in bytes_teacher or pixelsha in pixels_teacher:reason='duplicate_of_teacher_training_pool'
            elif pixelsha in palm_pixels:reason='duplicate_of_PALM'
            elif pixelsha in seen:reason='duplicate_inside_official_test'
            eligible=reason is None
            if eligible:seen[pixelsha]=key
            else:excluded.append(dict(image_id=key,reason=reason,teacher_ids=bytes_teacher.get(digest,pixels_teacher.get(pixelsha,[])),retained_test=seen.get(pixelsha)))
            points=np.array([fvs['Testing'][original],ods['Testing'][original]])
            assert np.all(points>=0) and np.all(points<[w,h]) and not np.any(np.all(points==0,axis=1))
            path=DATA/'images'/Path(name).name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
            rgb,geo=letterbox(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),512);radius,low=estimate_field(image)
            records.append(dict(image_id=key,original_filename=Path(name).name,image_path=str(path.relative_to(ROOT)),source='IDRiD_official_test',split='official_test',
                                width=w,height=h,fovea_x=float(points[0,0]),fovea_y=float(points[0,1]),od_x=float(points[1,0]),od_y=float(points[1,1]),
                                sha256=digest,decoded_sha256=pixelsha,experiment_eligible=eligible,exclusion_reason=reason))
            cache.append(dict(image_id=key,source='IDRiD_official_test',split='official_test',image_path=str(path),image=rgb,geometry=geo,
                              points=original_to_network(points,geo).astype(np.float32),original_points=points,valid=np.ones(2,bool),
                              radius=radius,low_contrast=low,fov_fallback=False,experiment_eligible=eligible))
    save(DATA/'annotations.json',records);torch.save(cache,WORK/'idrid_official_test_cache.pt')
    report=dict(source=verified,mirror_training_image_byte_matches=matches,mirror_training_label_matches=label_matches,
                official_test_files=103,eligible_unseen_unique_test=sum(r['experiment_eligible'] for r in records),excluded=excluded,
                protocol='No test image enters training or model/hyperparameter selection. IDs use separate IDRiD_TEST namespace; image file/pixel duplicate audit across teacher and all PALM splits',
                subject_caveat='Image-disjoint; subject identifiers unavailable, so patient-disjointness cannot be independently audited')
    save(WORK/'idrid_official_test_audit.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
