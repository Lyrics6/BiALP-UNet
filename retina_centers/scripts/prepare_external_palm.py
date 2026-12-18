"""Read the official PALM archive without modifying its split or annotation files."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import csv, hashlib, json, sys, xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from retina_centers.detector import read_image
from retina_centers.heatmap_geometry import letterbox,original_to_network
from retina_centers.neural_centers import estimate_field

WORK=ROOT/'work/external_palm_v1';DATA=ROOT/'data/external/palm'
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def xlsx_rows(content):
    """The provided sheet has three plain columns; preserve their column addresses."""
    with ZipFile(BytesIO(content)) as z:
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            shared=[''.join(t.text or '' for t in s.findall('.//m:t',NS)) for s in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',NS)]
        result=[]
        for row in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//m:sheetData/m:row',NS):
            cells={}
            for c in row.findall('m:c',NS):
                v=c.find('m:v',NS);value='' if v is None else v.text
                if c.get('t')=='s':value=shared[int(value)]
                elif c.get('t')=='inlineStr':value=''.join(t.text or '' for t in c.findall('.//m:t',NS))
                cells[''.join(s for s in c.get('r') if s.isalpha())]=value
            if cells.get('A'):result.append(cells)
        return result


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4)
    archive=DATA/'PALM.zip';verified=json.loads((WORK/'download_verified.json').read_text(encoding='utf8'))
    assert hashlib.file_digest(archive.open('rb'),'md5').hexdigest()==verified['md5']
    idrid={};pixel_idrid={}
    for r in csv.DictReader((ROOT/'data/idrid/annotations.csv').open(encoding='utf-8-sig')):
        path=ROOT/'data/idrid'/r['image_path'];h=hashlib.sha256(path.read_bytes()).hexdigest()
        idrid.setdefault(h,[]).append(r['image_id'])
        image=read_image(path);pixel_idrid.setdefault(hashlib.sha256(image.tobytes()).hexdigest(),[]).append(r['image_id'])
    cache=[];records=[];groups={};pixel_groups={};overlaps=[];counts={}
    with ZipFile(archive) as z:
        names=set(z.namelist())
        for split in ['Training','Validation','Testing']:
            table=xlsx_rows(z.read(f'PALM/{split}/Fovea Localization.xlsx'))
            assert table[0]=={'A':'imgName','B':'Fovea_X','C':'Fovea_Y'},table[0]
            labels={r['A']:(float(r['B']),float(r['C'])) for r in table[1:]}
            images=sorted(n for n in names if n.startswith(f'PALM/{split}/Images/') and n.lower().endswith('.jpg'))
            assert len(images)==400 and len(labels)==400
            for name in images:
                filename=Path(name).name;key=f'PALM_{split}_{Path(filename).stem}';raw=z.read(name)
                sha=hashlib.sha256(raw).hexdigest();image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                assert image is not None,name
                h,w=image.shape[:2];pixelsha=hashlib.sha256(image.tobytes()).hexdigest()
                groups.setdefault(sha,[]).append(key);pixel_groups.setdefault(pixelsha,[]).append(key)
                if sha in idrid or pixelsha in pixel_idrid:
                    overlaps.append(dict(palm_id=key,idrid_ids=sorted(set(idrid.get(sha,[])+pixel_idrid.get(pixelsha,[])))))
                path=DATA/'images'/split/filename;path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():path.write_bytes(raw)
                assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
                fv=np.array(labels[filename],float);valid_fv=not np.all(fv==0)
                mask_name=f'PALM/{split}/Disc Masks/{Path(filename).stem}.bmp';valid_od=mask_name in names
                od=None;mask_area=None;mask_bbox=None
                if valid_od:
                    mask=cv2.imdecode(np.frombuffer(z.read(mask_name),np.uint8),cv2.IMREAD_GRAYSCALE)
                    assert mask.shape==(h,w) and set(np.unique(mask)).issubset({0,255}),mask_name
                    yy,xx=np.nonzero(mask==0);mask_area=len(xx)
                    assert 10<mask_area<h*w*.5,mask_name
                    od=np.array([xx.mean(),yy.mean()]);mask_bbox=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
                points=np.array([fv if valid_fv else [w/2,h/2],od if valid_od else [w/2,h/2]])
                valid=np.array([valid_fv,valid_od],bool)
                assert np.all(points[valid]>=0) and np.all(points[valid]<[w,h]),key
                fallback=False
                try:radius,low=estimate_field(image)
                except (ValueError,IndexError):radius,low=min(w,h)/2,True;fallback=True
                rgb,geo=letterbox(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),512)
                record=dict(image_id=key,source='PALM',split=split,image_path=str(path.relative_to(ROOT)),
                            sha256=sha,decoded_sha256=pixelsha,width=w,height=h,
                            fovea_x=float(fv[0]) if valid_fv else None,fovea_y=float(fv[1]) if valid_fv else None,
                            od_x=float(od[0]) if valid_od else None,od_y=float(od[1]) if valid_od else None,
                            fovea_valid=valid_fv,od_valid=valid_od,od_label_source='centroid_of_official_disc_mask' if valid_od else 'not_visible',
                            od_mask_area=mask_area,od_mask_bbox=mask_bbox,radius=radius,fov_fallback=fallback)
                records.append(record)
                cache.append(dict(image_id=key,source='PALM',split=split,image_path=str(path),image=rgb,geometry=geo,
                                  points=original_to_network(points,geo).astype(np.float32),original_points=points,
                                  valid=valid,radius=radius,low_contrast=low,fov_fallback=fallback))
                if len(records)%100==0:print('Prepared',len(records),'/1200',flush=True)
            these=[r for r in records if r['split']==split]
            counts[split]=dict(images=len(these),fovea=sum(r['fovea_valid'] for r in these),od=sum(r['od_valid'] for r in these),fov_fallback=sum(r['fov_fallback'] for r in these))
    duplicates=[v for v in groups.values() if len(v)>1];pixel_dupes=[v for v in pixel_groups.values() if len(v)>1]
    assert not overlaps,overlaps
    # Official partitions contain exact duplicates. Preserve originals, but train/validate/test
    # on nonoverlapping decoded-pixel groups. Earlier partition has priority; later copies excluded.
    seen={};excluded=[];clean_counts={}
    for record,item in zip(records,cache):
        digest=record['decoded_sha256'];keep=digest not in seen
        record['experiment_eligible']=keep;item['experiment_eligible']=keep
        if keep:seen[digest]=record['image_id']
        else:excluded.append(dict(image_id=record['image_id'],retained=seen[digest],split=record['split']))
    for split in counts:
        these=[r for r in records if r['split']==split and r['experiment_eligible']]
        clean_counts[split]=dict(images=len(these),fovea=sum(r['fovea_valid'] for r in these),od=sum(r['od_valid'] for r in these))
    save(DATA/'annotations.json',records)
    torch.save(cache,WORK/'palm_cache.pt')
    audit=dict(source=verified,counts=counts,clean_counts=clean_counts,excluded_duplicates=excluded,exact_byte_duplicates=duplicates,exact_decoded_pixel_duplicates=pixel_dupes,
               cross_idrid_overlaps=overlaps,annotation_order=['fovea','optic_disc'],
               invisible_fovea='Official (0,0) excluded from that head loss and metrics; missing OD masks excluded likewise',
               optic_disc_target='Mean x/y of all zero-valued foreground pixels in the original-size official disc mask; different annotation definition from IDRiD point labels',
               split_policy='Preserve official assignments. Within each decoded-pixel group retain first sorted image, priority Training > Validation > Testing; exclude later duplicate copies from training and evaluation. Testing otherwise held out until selection frozen',
               subject_policy='Publication describes patient-disjoint splits, but actual archive contains exact cross-split duplicates; remove these explicitly. Subject IDs unavailable; pixel duplicate audit is not proof of patient separation')
    save(WORK/'data_audit.json',audit);print(json.dumps(dict(raw=counts,clean=clean_counts)),flush=True)


if __name__=='__main__':main()
