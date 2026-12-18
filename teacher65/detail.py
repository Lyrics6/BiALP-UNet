from panels import *
labels={'HE':'出血','EX':'硬性渗出','MA':'微动脉瘤','SE':'软性渗出'}
def find(k):
 b=W/'逐图'/k
 pred=mask(b/'stage651_BCD.png')
 gt,cats=getGT(k,pred.shape)
 def isum(m,side):
  q=cv2.integral(m.astype('uint8'),sdepth=cv2.CV_32S)
  return (q[side::48,side::48]-q[side::48,:-side:48]-q[:-side:48,side::48]+q[:-side:48,:-side:48])
 out=[]
 for side in (384,576,864):
  tp=isum(pred&gt,side);g=isum(gt,side);n=isum(pred,side)
  dice=2*tp/np.maximum(g+n,1)
  for t,y in cats.items():
   if (t=='MA' and side>384) or (t!='MA' and side<576):continue
   a=isum(y,side);e=isum(y&pred,side)
   score=dice*np.minimum(1,a/(side*side*(.006 if t=='MA' else .075)))**.35*(a/np.maximum(g,1))**.5*(e/np.maximum(a,1))**.25
   m=side//48//4
   mid=isum(y,side-2*m*48)[m:-m,m:-m]
   inner=isum(y,side-96)[1:-1,1:-1]
   score*=np.sqrt(mid/np.maximum(1,a))*(inner/np.maximum(1,a))**2
   score[0,:]=0;score[:,0]=0
   i,j=np.unravel_index(np.argmax(score),score.shape)
   if score[i,j]>.12:out.append(dict(image=k,kind=t,x=int(j*48),y=int(i*48),width=side,ranking=float(score[i,j]),crop_Dice=float(dice[i,j]),image_Dice=J(b/'scores.json')['dice']))
 return out
def draw(r):
 k=r['image'];t=r['kind'];b=W/'逐图'/k
 x,y,s=r['x'],r['y'],r['width']
 orig=Image.open(b/'original.jpg').convert('RGB');box=x,y,x+s,y+s
 raw=np.array(orig.crop(box));gt=mask(b/'annotation.png')[y:y+s,x:x+s];pred=mask(b/'stage651_BCD.png')[y:y+s,x:x+s]
 assert abs(2*(gt&pred).sum()/(gt.sum()+pred.sum())-r['crop_Dice'])<1e-8
 g=raw.copy();p=raw.copy();a=raw.copy()
 def paint(img,m,col):
  img[m]=np.uint8(.42*img[m]+.58*np.array(col))
 paint(g,gt,[255,200,58]);paint(p,pred,[60,251,225])
 for c,m in [([50,251,191],gt&pred),([255,177,35],gt&~pred),([255,69,153],pred&~gt)]:paint(a,m,c)
 ImageDraw.Draw(orig).rectangle(box,outline='#74fcde',width=20)
 panel=header(k,'病灶局部放大　|　'+labels[t]+'示例','从已核验的标注中挑选局部重合较好的区域。以人工标注命名，预测使用 6.5.1 B+C+D的四类病灶并集。')
 for i,(title,im) in enumerate([('原图局部',raw),('人工标注',g),('模型预测',p),('像素对照',a)]):
  txt(panel,56+i*580,230,title,35,white,True);paste(panel,Image.fromarray(im),56+i*580,298,550,550)
 paste(panel,orig,54,895,530,396)
 txt(panel,650,926,'绿色为命中，橙色为漏检，粉色为误报。',39,mint,True)
 txt(panel,650,1026,'全图 Dice %.4f　　精选区域 Dice %.4f'%(r['image_Dice'],r['crop_Dice']),38)
 txt(panel,650,1122,'左图方框为放大位置，左上角 (%d, %d)，边长 %d px。'%(x,y,s),30,grey)
 txt(panel,650,1200,'局部展示用于解释模型找到了什么，整体表现按全部 15 张原图计算。',30,grey)
 save(panel,k+'_'+t+'_局部')
if __name__=='__main__':
 import time
 folder=D/'centered651';folder.mkdir(exist_ok=True)
 for iteration in range(1200):
  for k in match:
   if not (W/'逐图'/k/'scores.json').exists() or (folder/(k+'.json')).exists():continue
   (folder/(k+'.json')).write_text(json.dumps(find(k)),'utf8')
  if len(list(folder.glob('*.json')))==15:break
  time.sleep(3)
 pool=sum([J(q)for q in sorted(folder.glob('*.json'))],[])
 selected=[]
 for t in ['HE','EX','SE','MA']:
  r=max((q for q in pool if q['kind']==t),key=lambda q:q['ranking'])
  draw(r);selected.append(r);print(r)
 write('04_精选区域.csv',selected)
