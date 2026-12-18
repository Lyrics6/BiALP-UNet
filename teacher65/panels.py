"""Build reproducible comparison figures from true input pixels and fixed predictions."""
from metrics import *
from PIL import ImageDraw,ImageFont
from functools import lru_cache
A=W/'展示图';A.mkdir(exist_ok=True)
bg='#0e202d';white='#f4f8fa';grey='#b8cdd7';mint='#73ebcd';blue='#54beff';orange='#ffc76b'
@lru_cache(None)
def font(n,bold=False):return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',n)
def txt(p,x,y,s,n=30,col=white,bold=False):
 d=ImageDraw.Draw(p);d.text((x,y),s,font=font(n,bold),fill=col,anchor='lt')
 assert d.textlength(s,font=font(n,bold))+x<=p.width,(s,x)
def header(k,title,note):
 p=Image.new('RGB',(2400,1350),bg)
 txt(p,56,36,title,54,white,True);txt(p,56,120,note,30,grey)
 txt(p,1965,49,k,38,mint,True)
 return p
def paste(p,im,x,y,w,h):
 if isinstance(im,P):im=Image.open(im)
 im=im.convert('RGB');scale=min(w/im.width,h/im.height)
 im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
 p.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))
def grid(k,title,note,imgs,line):
 p=header(k,title,note)
 for i,(name,img) in enumerate(imgs):
  x=54+i%3*772;y=185+i//3*540
  txt(p,x,y,name,32,mint if i in [0,5] else white,True)
  paste(p,img,x,y+50,748,462)
 txt(p,52,1281,line,28,grey)
 return p
def save(p,name):
 p.save(A/(name+'.png'),compress_level=2)
 p.resize((1200,675),Image.Resampling.LANCZOS).save(A/(name+'.jpg'),quality=91)
def marks(src,k):
 im=src.copy()
 r=coord[k];d=ImageDraw.Draw(im)
 for t in ['od','fovea']:
  x,y=(float(r['proposals_'+t+'_'+i]) for i in 'xy')
  u,v=(float(r[t+'_gt_'+i]) for i in 'xy')
  d.ellipse((x-62,y-62,x+62,y+62),outline='#00e9ff',width=17)
  d.line((u-39,v,u+39,v),fill='#ffe953',width=15)
  d.line((u,v-39,u,v+39),fill='#ffe953',width=15)
 return im
def card(k):
 b=W/'逐图'/k
 s=J(b/'scores.json')
 if s.get('version')!='6.5.1':raise ValueError(k)
 im=Image.open(b/'original.jpg').convert('RGB');marked=marks(im,k)
 panel=grid(k,'基础任务　|　双中心定位与眼底预处理','青色圆圈为预测点，黄色十字为人工点。两点确定方向、旋转、缩放和平移，随后在有效视野内统一颜色。',
 [('a　固定参考图 · DRIVE 24',P('basic_v6/reference/reference.png')),('b　老师原图与双中心',marked),('c　空域对齐',b/'aligned.png'),('d　颜色归一化',b/'normalized.png'),('e　血管分割',b/'vessel_mask.png'),('f　保护病灶后填充血管',b/'filled.png')],
 '视盘中心误差 %.2f px　　 黄斑中心误差 %.2f px　　 两项误差均在原图上计算。白色血管中仅有通过修复检查的部分参与填充。'%(s['od_error'],s['fovea_error']))
 save(panel,k+'_基础')
 marked.thumbnail((1920,1300));marked.save(b/'centers.jpg',quality=94)
 pred=mask(b/'stage651_BCD.png');x=np.array(im)
 def blend(m,c):
  # Line visibility in projections at reduced size. All scores use the untouched original masks.
  x[m]=np.uint8(.28*x[m]+.72*np.array(c))
 blend(pred,[56,253,208]);overlay=Image.fromarray(x.copy())
 overlay.thumbnail((1920,1300));overlay.save(b/'overlay.jpg',quality=95)
 if k in match:
  gt=mask(b/'annotation.png');x=np.array(im)
  blend(gt&pred,[52,255,200]);blend(gt&~pred,[255,184,45]);blend(pred&~gt,[255,69,150])
  item=Image.fromarray(x);item.thumbnail((1920,1300));item.save(b/'comparison.jpg',quality=95)
  last=('f　对照标注 · 绿命中 / 橙漏检 / 粉误报',item)
  note='标注来自同照片的公开分割集 '+match[k]+'。重编码配对回查，图号与定位集不同。'
  foot='Dice %.4f　　 像素召回率 %.2f%%　　 精确率 %.2f%%　　 标注块命中 %d / %d　　 数值按原图掩膜计算，单图效果仅供展示。'%(s['dice'],s['recall']*100,s['precision']*100,s['hit'],s['blocks'])
 else:
  note='困难定位示例。未配对病灶标注，仅展示候选区域。此图与公开分割集的 IDRiD_81 属于不同编号体系。'
  last=('f　最终二值候选掩膜',b/'stage651_BCD.png')
  foot='本图可以讨论定位纠偏和正常结构响应。残差高亮只表示与估计背景不同，图中候选区域未经病灶真值核验。'
 panel=grid(k,'拓展任务　|　正常背景重建与视盘误报抑制',note,
 [('a　老师原图',im),('b　血管填充后',b/'filled.png'),('c　自适应 PCA 背景',b/'background.png'),('d　PCA 异常响应',b/'response.png'),('e　6.5.1 B+C+D · 青色候选',overlay),last],foot)
 save(panel,k+'_拓展')
 print(k,flush=True)
def vessel():
 data=C(D/'vessels/metrics.csv');write('02_老师血管33张.csv',data)
 for g in ['DRIVE','STARE','HRF']:
  rows=[r for r in data if r['dataset']==g]
  r=max(rows,key=lambda r:float(r['dice']))
  name=g.lower()+'_'+r['id'];src=D/'vessels'/name
  b=W/'血管复核'/name;b.mkdir(exist_ok=True,parents=True)
  for file in src.iterdir():shutil.copyfile(file,b/file.name)
  p=header(g+'  '+r['id'],'基础任务　|　血管分类器留出图复核','血管子模块在原图坐标单独运行，采用第一位标注者或数据包提供的人工掩膜。此处尚未执行出血保护和填充。')
  for i,(title,key) in enumerate([('老师原图','source.jpg'),('人工标注','truth.png'),('血管分类器预测','prediction.png')]):
   txt(p,55+772*i,255,title,35,mint,True);paste(p,b/key,55+772*i,330,745,730)
  txt(p,54,1144,'展示图 Dice %.4f　　 本组 %d 张平均 Dice %.4f　　 精选本组 Dice 最高的案例。'%(float(r['dice']),len(rows),np.mean([float(a['dice']) for a in rows])),34,white)
  save(p,g+'_血管')
if __name__=='__main__':
 vessel()
 import time
 for i in range(1100):
  for q in sorted((W/'逐图').glob('*/scores.json')):card(q.parent.name)
  if len(list(A.glob('*_拓展.jpg')))==16:break
  time.sleep(4)
