"""One-way scoring. Only saved predictions and official annotations are read here."""
from inventory import *
import shutil
cv2.setNumThreads(2)
F=P('extension_restart_20261211/data_sources/A. Segmentation')
coord={r['image_id']:r for r in C('basic_center_comparison/paired_413.csv')}
match={r['nearest_id']:r['segmentation_image'] for r in J('extension_restart_20261211/data_sources/segmentation_verified_content_matches.json')}
def mask(path):return np.asarray(Image.open(path).convert('L'))>0
def source(k):return P('retina_centers/data/idrid/images')/(k+'.jpg')
def getGT(k,shape):
 gt=np.zeros(shape,bool)
 cats={}
 if k not in match:return gt,cats
 s=match[k]
 for kind in ('MA','HE','EX','SE'):
  p=list(F.rglob(s+'_'+kind+'.tif'))
  if not p:
   assert kind=='SE'
   continue
  a=mask(p[0]);assert a.shape==shape
  gt|=a;cats[kind]=a
 return gt,cats
def run(k):
 src=source(k);up=D/'up'/k;res=D/'result'/k
 a=J(up/'basic.json');r=J(res/'result.json')
 assert r['source']==coord[k]['photo_sha256']==digest(src.read_bytes())
 assert a['outside_change']==0 and a['version'].endswith('_full')
 assert np.max(np.abs(np.asarray(a['centers'])-np.array([[float(coord[k][f'proposals_{t}_{i}'])for i in 'xy']for t in ['od','fovea']])))<.1
 pred=mask(res/'stage65_joint.png')
 assert r['joint']==int(pred.sum()) and np.array_equal(pred,mask(res/'stage65_dots.png')|mask(res/'stage65_area.png'))
 assert pred.shape==Image.open(src).size[::-1]
 b=W/'逐图'/k;b.mkdir(exist_ok=True,parents=True)
 for p in ['aligned','normalized','vessel_mask','repair_mask','filled','fov','background','global_rgb','local','response','hemorrhage_protection_mask']:
  shutil.copyfile(up/(p+'.png'),b/(p+'.png'))
 for p in ['stage65_joint.png','regions_calibrated.json','types_calibrated.png']:shutil.copyfile(res/p,b/p)
 shutil.copyfile(up/'basic.json',b/'basic.json')
 shutil.copyfile(src,b/'original.jpg')
 gt,classes=getGT(k,pred.shape)
 path=P('stage6/experiments651')
 official=path/'BCD'/(k+'.png') if k in match else path/'extra081/stage651_BCD.png'
 refined=mask(official)
 assert refined.shape==pred.shape and not np.any(refined&~pred)
 if k in match:
  assert next(x for x in C(path/'predictions.csv') if x['id']==k)['source']==r['source']
 else:assert J(path/'extra081/result.json')['source']==r['source']
 shutil.copyfile(official,b/'stage651_BCD.png')
 pred=refined
 row=dict(version='6.5.1',arm='BCD',image=k,label=match.get(k,''),method=r['method'],prediction=int(pred.sum()),od_error=float(coord[k]['proposals_od']),fovea_error=float(coord[k]['proposals_fovea']),source=r['source'])
 if k in match:
  alt=next(F.rglob(match[k]+'.jpg'))
  x=cv2.imdecode(np.fromfile(src,'u1'),1);y=cv2.imdecode(np.fromfile(alt,'u1'),1)
  diff=cv2.absdiff(x,y)
  mae=float(diff.mean());assert mae<3 and np.percentile(diff[::4,::4],95)<=7
  del x,y,diff
  Image.fromarray(gt.astype('u1')*255).save(b/'annotation.png',compress_level=1)
  tp=int((gt&pred).sum());g=int(gt.sum());n=int(pred.sum())
  row.update(match_mae=mae,tp=tp,fp=n-tp,fn=g-tp,precision=tp/max(n,1),recall=tp/g,dice=2*tp/(g+n))
  hit=total=c25=0
  for t in ['MA','HE','EX','SE']:
   if t not in classes: row[t]='';continue
   a=classes[t]; row[t]=int((a&pred).sum())/int(a.sum())
   sz,l=cv2.connectedComponents(a.astype('u1'),connectivity=8)
   size=np.bincount(l.ravel())[1:];inter=np.bincount(l[pred],minlength=sz)[1:]
   total+=sz-1;hit+=int((inter>0).sum());c25+=int((inter*4>=size).sum())
   del l
  row.update(blocks=total,hit=hit,covered25=c25)
 (b/'scores.json').write_text(json.dumps(row,indent=2),'utf8')
 return row
if __name__=='__main__':
 import time
 for i in range(1300):
  out=[]
  for k in list(match)+['IDRiD_081']:
   if not (D/'result'/k/'result.json').is_file():continue
   file=W/'逐图'/k/'scores.json'
   row=run(k)
   if k in match:out.append(row)
  if out:write('03_老师病灶15张.csv',out)
  if len(out)==15 and (W/'逐图/IDRiD_081/scores.json').exists():break
  time.sleep(4)
 print(len(out),{k:np.mean([r[k]for r in out]) for k in ['precision','recall','dice']})
