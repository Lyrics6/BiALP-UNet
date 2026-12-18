from pathlib import Path as P
import sys,os,csv,io,zipfile,tarfile,gzip,hashlib,json,collections
from PIL import Image
import cv2,numpy as np
D=P(__file__).resolve().parent
os.chdir(D.parent)
W=D/'展示结果'; W.mkdir(exist_ok=True)
def J(p):return json.loads(P(p).read_text('utf-8-sig'))
def C(p):return list(csv.DictReader(P(p).read_text('utf-8-sig').splitlines()))
def write(name,rows):
 with (W/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(b):return hashlib.sha256(b).hexdigest()
def zip1(g):return zipfile.ZipFile(next(P().glob(g)))
def thumb(b):
 im=cv2.imdecode(np.frombuffer(b,'u1'),cv2.IMREAD_REDUCED_GRAYSCALE_8)
 return cv2.resize(im,(96,64),interpolation=cv2.INTER_AREA).astype('f')
def audit():
 db={}
 def add(ds,k,h,role):
  v=db.setdefault((ds,h),[set(),set()])
  v[0].add(k);v[1].add(role)
 centers={i['image_id']:i for i in C('basic_fusion/centers_413.csv')}
 labels={i['image_id']:i for i in C('basic_center_comparison/paired_413.csv')}
 pairs={i['nearest_id']:i['segmentation_image'] for i in J('extension_restart_20261211/data_sources/segmentation_verified_content_matches.json')}
 src=zip1('*视盘标注.zip')
 teacher=[];bank={};m={}
 for n in sorted(src.namelist()):
  if not n.lower().endswith('.jpg'):continue
  k=P(n).stem;b=src.read(n);h=digest(b)
  if 'Training c/' in n:m[h]=(k,b);continue
  a=centers[k];r=labels[k]
  assert h==a['source_sha256']==digest(P('retina_centers/data/idrid/images',k+'.jpg').read_bytes())
  add('IDRiD',k,h,'老师双中心')
  teacher.append({'老师图号':k,'视盘x':a['od_x'],'视盘y':a['od_y'],'黄斑x':a['fovea_x'],'黄斑y':a['fovea_y'],'视盘误差px':r['proposals_od'],'黄斑误差px':r['proposals_fovea'],'视盘误差占FOV':float(r['proposals_od'])/float(r['diameter']),'黄斑误差占FOV':float(r['proposals_fovea'])/float(r['diameter']),'相同照片':r['duplicate_of'],'纠偏':a['proposal_applied'],'病灶标注编号':pairs.get(k,''),'sha256':h})
  if h not in bank:bank[h]=(k,thumb(b))
 assert len(teacher)==413 and len(bank)==408
 write('01_老师双中心413条.csv',teacher)
 for r in J('retina_centers/data/external/idrid_official_test/annotations.json'):
  if r['image_id']=='IDRiD_TEST_064':continue
  b=P('retina_centers',r['image_path']).read_bytes();h=digest(b)
  add('IDRiD',r['image_id'],h,'外部定位回查')
  bank[h]=(r['image_id'],thumb(b))
 assert len(bank)==510
 he=J('basic_v6/runtime/he_v6/split.json')
 for part in ['train','validation']:
  for r in he[part]:
   h=r['sha256'];assert h in m
   add('IDRiD','seg_'+r['id'],h,'老师分割图·出血保护'+part)
 for r in J('lesion_extension/heldout_manifest_v2.json')['rows']:
  if r['role']=='lesion_test':m[r['sha256']]=(P(r['image_path']).stem,P(r['image_path']).read_bytes())
 for r in J('stage6/experiments651/training.json'):
  assert r['photo'] in m
  add('IDRiD','seg_'+r['key'],r['photo'],'6.5.1视盘轮廓训练')
 audit=[]
 keys=list(bank)
 ar=np.stack([v[1] for v in bank.values()])
 for h,(k,b) in m.items():
  if ('IDRiD',h) not in db and int(k[-2:])<=54:continue
  if int(k[-2:])>54:add('IDRiD','seg_'+k,h,'外部病灶回查')
  scores=np.abs(ar-thumb(b)).mean((1,2));i=int(scores.argmin());bh=keys[i]
  j,th=bank[bh]
  mae=999
  if scores[i]<3:
   path=P('retina_centers/data/idrid/images')/(j+'.jpg') if not j.startswith('IDRiD_TEST') else P('retina_centers/data/external/idrid_official_test/images')/('IDRiD_'+j[-3:]+'.jpg')
   x=cv2.imdecode(np.frombuffer(b,'u1'),1);y=cv2.imdecode(np.fromfile(path,'u1'),1)
   if x.shape==y.shape:mae=float(cv2.absdiff(x,y).mean())
  confirmed=mae<3 and sorted(scores)[1]>scores[i]+1
  audit.append(dict(segmentation=k,localization=j,thumb_MAE=float(scores[i]),next_MAE=float(sorted(scores)[1]),RGB_MAE=mae if mae<999 else '',same=int(confirmed),sha=h,matched_sha=bh))
  if k in pairs.values():
   alias=next(x for x in pairs if pairs[x]==k)
   assert centers[alias]['source_sha256']==bh and confirmed
 write('IDRiD_跨任务复核.csv',audit)
 excluded={r['image_id'] for r in J('retina_centers/work/external_palm_v1/data_audit.json')['excluded_duplicates']}
 for r in J('retina_centers/data/external/palm/annotations.json'):
  if r['image_id'] not in excluded:add('PALM',r['image_id'],r['sha256'],'双中心对照'+r['split'])
 for r in J('extension_train_20261212/train_manifest.json')['rows']:
  if r['image_id'].startswith('rfmid'):add('RFMiD',r['image_id'],r['sha256'],'早期'+r['role'])
 for name in ['active','heldout']:
  for r in J('lesion_extension/'+name+'_manifest_v2.json')['rows']:
   add(r['source_dataset'],r['image_id'],r['sha256'],r['role'])
 weak={r['key'] for r in J('stage6/experiments65/patches.json')['rows'] if r['role']=='cal' and r['weak']}
 for r in J('stage6/experiments62/split.json')+J('stage6/experiments64/records.json'):
  ds='RFMiD' if r['role'].startswith('normal') else r['key'].split('_')[0]
  add(ds,r['key'],r['digest'],r['role'])
  if r['key'] in weak:add(ds,r['key'],r['digest'],'6.5增训')
 for ds,pat,prefix in [('HRF','*all retina*zip','images/'),('DRIVE','*血管抽取*zip','')]:
  z=zip1(pat)
  for n in z.namelist():
   if n.startswith(prefix) and n.lower().endswith(('.jpg','.tif')):add(ds,P(n).stem,digest(z.read(n)),'血管')
 z=zip1('*正常*zip')
 for n in z.namelist():
  if n.endswith('.tif'):assert ('DRIVE',digest(z.read(n))) in db
 z=zip1('*血管标注*zip')
 for n in z.namelist():
  if n.startswith('The twenty') and n.endswith('tar'):
   with tarfile.open(fileobj=io.BytesIO(z.read(n))) as f:
    for a in f.getmembers():
     if a.name.endswith('.gz'):add('STARE',a.name.split('.')[0],digest(gzip.decompress(f.extractfile(a).read())),'血管')
 rows=[{'数据库':ds,'原图或实验代号':' | '.join(sorted(k)),'用途':' | '.join(sorted(roles)),'SHA256':h} for (ds,h),(k,roles) in sorted(db.items())]
 write('数据库使用明细.csv',rows)
 remap={a['sha']:a['matched_sha'] for a in audit if a['same']}
 photos={}
 for (ds,h),(ids,roles) in db.items():
  k=remap.get(h,h)
  t=photos.setdefault((ds,k),[set(),set(),set()])
  t[0].update(ids);t[1].update(roles);t[2].add(h)
 write('数据库照片归并.csv',[{'数据库':ds,'照片代表SHA256':k,'原图或实验代号':' | '.join(sorted(i)),'用途':' | '.join(sorted(r)),'源文件数':len(v)} for (ds,k),(i,r,v) in sorted(photos.items())])
 print('photo counts',collections.Counter(ds for ds,k in photos),len(photos))
 print(collections.Counter(r['数据库'] for r in rows),len(rows),len(set(r['SHA256']for r in rows)),collections.Counter((int(r['segmentation'][-2:])>54,r['same']) for r in audit))
if __name__=='__main__':audit()
