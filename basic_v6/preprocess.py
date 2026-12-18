from pathlib import Path
import zipfile,csv,io,json
import numpy as np
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent

def transform(points,target):
 p=np.asarray(points,float);q=np.asarray(target,float)
 # 先按视盘相对于黄斑的方向统一左右眼，再求相似变换。
 flip=np.eye(2)
 if (p[1,0]-p[0,0])*(q[1,0]-q[0,0])<0:flip[0,0]=-1
 v=flip@(p[1]-p[0]);u=q[1]-q[0]
 if np.linalg.norm(v)<1:raise ValueError('中心距离过小')
 a=np.dot(v,u)/np.dot(v,v);b=(v[0]*u[1]-v[1]*u[0])/np.dot(v,v)
 A=np.array([[a,-b],[b,a]])@flip;t=q[0]-A@p[0]
 M=np.eye(3);M[:2,:2]=A;M[:2,2]=t
 assert np.max(np.abs((A@p.T).T+t-q))<1e-7
 return M

def warp(im,M,size,mask=False):
 inv=np.linalg.inv(M)
 return im.transform(size,Image.Transform.AFFINE,tuple(inv[:2].ravel()),resample=Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR)

def normalize(im,reference,mask,refmask):
 a=np.asarray(im,dtype=float);r=np.asarray(reference,dtype=float);m=np.asarray(mask)>0;n=np.asarray(refmask)>0
 if m.sum()<100 or n.sum()<100:raise ValueError('有效视野不足')
 mu=a[m].mean(0);sd=a[m].std(0);rm=r[n].mean(0);rs=r[n].std(0)
 out=(a-mu)*rs/np.maximum(sd,1e-6)+rm
 clip=float(np.mean((out[m]<0)|(out[m]>255)));out=np.clip(out,0,255);out[~m]=0
 return Image.fromarray(np.uint8(np.round(out))),dict(input_mean=mu.tolist(),input_std=sd.tolist(),reference_mean=rm.tolist(),reference_std=rs.tolist(),clipped_fraction=clip)

def fov(im):
 a=np.asarray(im);return Image.fromarray(np.uint8(a.max(2)>20)*255)

def main():
 out=R/'results';out.mkdir(exist_ok=True);data=R/'data';data.mkdir(exist_ok=True)
 z=zipfile.ZipFile('大作业二-视盘标注.zip')
 def centers(term):
  name=next(n for n in z.namelist() if term in n and n.endswith('.csv'))
  (data/Path(name).name).write_bytes(z.read(name))
  return {row[0]:(float(row[1]),float(row[2])) for row in list(csv.reader(io.StringIO(z.read(name).decode('utf-8-sig'))))[1:] if len(row)>2 and row[1] and row[2]}
 disc=centers('OD_Center');mac=centers('Fovea_Center');files={Path(n).stem:n for n in z.namelist() if n.lower().endswith('.jpg')}
 keys=sorted(set(disc)&set(mac)&set(files));refkey='IDRiD_001';ref=Image.open(io.BytesIO(z.read(files[refkey]))).convert('RGB');scale=768/ref.width;size=(768,round(ref.height*scale));target=np.array([disc[refkey],mac[refkey]])*scale;ref=ref.resize(size);rm=fov(ref);rows=[];panels=[]
 for key in keys:
  im=Image.open(io.BytesIO(z.read(files[key]))).convert('RGB');pts=[disc[key],mac[key]]
  if not all(0<=x<im.width and 0<=y<im.height for x,y in pts):continue
  M=transform(pts,target);aligned=warp(im,M,size);mask=warp(fov(im),M,size,True);norm,stats=normalize(aligned,ref,mask,rm)
  case=out/key;case.mkdir(exist_ok=True);aligned.save(case/'aligned.png');norm.save(case/'normalized.png');mask.save(case/'valid_mask.png')
  row=dict(id=key,coordinate_source='provided_manual_annotations',input_wh=im.size,centers_xy=pts,matrix=M.tolist(),**stats);rows.append(row)
  if len(panels)<6:
   panel=Image.new('RGB',(768*3,size[1]+35),'white');dr=ImageDraw.Draw(panel)
   for j,img in enumerate([im.resize(size),aligned,norm]):panel.paste(img,(j*768,35));dr.text((j*768+10,10),key+' '+['original','aligned','normalized'][j],fill='black')
   panels.append(panel)
 ref.save(out/'reference.png');(out/'metrics.json').write_text(json.dumps(dict(reference=refkey,reference_centers_xy=target.tolist(),matched=len(keys),processed=len(rows),cases=rows),indent=2),encoding='utf8')
 sheet=Image.new('RGB',(2304,(size[1]+35)*len(panels)),'white')
 for i,p in enumerate(panels):sheet.paste(p,(0,i*p.height))
 sheet.save(out/'comparison.jpg');print('Processed',len(rows),'images; reference',refkey)
if __name__=='__main__':main()
