from pathlib import Path
import io,gzip,tarfile,zipfile,sys,csv,hashlib,numpy as np,os
from PIL import Image
D=Path(__file__).resolve().parent
os.chdir(D.parent)
sys.path.insert(0,'basic_v6/runtime')
from retinal_vessels.segmentation import VesselSegmenter,estimate_fov
from retinal_vessels.repair import fill_vessels
def z(pat):return zipfile.ZipFile(next(Path().glob(pat)))
src=z('module3*.zip')
model=Path('basic_v6/runtime/models/vessel_ensemble.joblib')
assert src.read('models/vessel_ensemble.joblib')==model.read_bytes()
net=VesselSegmenter(model,3)
dr=z('*血管抽取*zip');hr=z('*all retina*zip');st=z('*血管标注*zip')
m={}
for n in st.namelist():
 if n.endswith('tar'):
  with tarfile.open(fileobj=io.BytesIO(st.read(n))) as f:
   for i in f.getmembers():
    if i.name.endswith('.gz'):m[i.name]=gzip.decompress(f.extractfile(i).read())
def bystem(z,key):
 return z.read(next(n for n in z.namelist() if n.lower().rsplit('.',1)[0]==key.lower()))
def read(a,mode):return np.array(Image.open(io.BytesIO(a)).convert(mode))
def output(p,t):Image.fromarray(t.astype('uint8')*255).save(p,compress_level=2)
rows=[]
for g in ['drive','stare','hrf']:
 for r in csv.DictReader(src.read('evidence/results/'+g+'/per_image_metrics.csv').decode('utf-8-sig').splitlines()):
  if r['method']!='ensemble' or r['split']!='test':continue
  k=r['image_id'];b=D/'vessels'/(g+'_'+k);b.mkdir(exist_ok=True,parents=True)
  if g=='drive':
   data=dr.read('test/images/'+k+'.tif');label=dr.read('test/1st_manual/'+k[:2]+'_manual1.gif');mask=dr.read('test/mask/'+k+'_mask.gif')
  if g=='stare':data,label,mask=m[k+'.ppm.gz'],m[k+'.ah.ppm.gz'],None
  if g=='hrf':data,label,mask=bystem(hr,'images/'+k),bystem(hr,'manual1/'+k),bystem(hr,'mask/'+k+'_mask')
  x=read(data,'RGB');y=read(label,'L')>127
  v=read(mask,'L')>127 if mask else estimate_fov(x)
  p=net.predict(x,v)['vessel_mask']
  tp=int((p&y&v).sum());fp=int((p&~y&v).sum());fn=int((~p&y&v).sum())
  dice=2*tp/(2*tp+fp+fn)
  rows.append(dict(dataset=g.upper(),id=k,dice=dice,precision=tp/(tp+fp),recall=tp/(tp+fn),tp=tp,fp=fp,fn=fn,previous_dice=r['dice'],source=hashlib.sha256(data).hexdigest()))
  output(b/'prediction.png',p);output(b/'truth.png',y);output(b/'field.png',v)
  im=Image.fromarray(x);im.thumbnail((1180,960));im.save(b/'source.jpg',quality=95)
  print(k,round(dice,5),round(dice-float(r['dice']),5),flush=True)
assert len(rows)==33
with (D/'vessels/metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
