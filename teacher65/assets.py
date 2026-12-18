from panels import *
import statistics as st
def centers():
 k='IDRiD_081';r=coord[k];orig=Image.open(source(k)).convert('RGB')
 x,y=[float(r[f'fovea_gt_{i}']) for i in 'xy']
 u,v=[float(r[f'original_fovea_{i}'])for i in 'xy'];a,b=[float(r[f'proposals_fovea_{i}'])for i in 'xy']
 cx,cy=int((x+u)/2),int((y+v)/2);z=620;box=(cx-z,cy-z,cx+z,cy+z)
 p=header(k,'双中心定位　|　困难样本的黄斑纠偏','黄色十字为人工黄斑中心，青色圆圈为预测点。三路线索来自辅助网络、视盘相对位置和血管弓。')
 for i,(name,px,py) in enumerate([('老师原图与放大范围',None,None),('纠偏前　%.2f px'%float(r['original_fovea']),u,v),('全部融合　%.2f px'%float(r['proposals_fovea']),a,b)]):
  q=orig.copy();d=ImageDraw.Draw(q)
  if i:
   d.ellipse((px-31,py-31,px+31,py+31),outline='#36edff',width=8)
   d.line((x-21,y,x+21,y),fill='#fff056',width=8);d.line((x,y-21,x,y+21),fill='#fff056',width=8)
   q=q.crop(box)
  else:d.rectangle(box,outline=mint,width=17)
  txt(p,55+772*i,242,name,39,white,True);paste(p,q,55+772*i,320,745,745)
 txt(p,54,1145,'本图黄斑误差减少 %.2f px　　全部 413 条定位记录的黄斑平均误差由 30.69 px 降至 28.37 px。'%(float(r['original_fovea'])-float(r['proposals_fovea'])),34,mint,True)
 txt(p,54,1233,'误差按原图像素计算。融合分支对本图仍保留人工复核提示。',30,grey)
 save(p,k+'_纠偏')
datasets=[
 ('IDRiD',531,'双中心、PCA、视盘分割与病灶回查','定位 510 张，分割 81 张含视盘训练 54 张。60 张重叠。'),
 ('DRIVE',40,'参考图、血管分类器','训练 16，验证 4，测试 20。正常图包的 39 张已包含在内。'),
 ('STARE',20,'血管分类器','训练 12，验证 4，测试 4。'),
 ('HRF',45,'血管分类器','训练 27，验证 9，测试 9。两份压缩包中的同一组图片仅计一次。'),
 ('PALM',1179,'双中心外部对照与混合训练实验','原 1200 张，去重后训练池 399，验证 396，测试 384。'),
 ('RFMiD',1118,'正常背景、历史筛查、正常图误报复核','历史池 1070，后续新增 48。正常 PCA 拟合取其中 62 张。'),
 ('DDR',483,'病灶网络训练与外部回查','训练 299，开发 80，回查 84 + 20。增训 53 张来自开发池。'),
 ('TJDR',60,'大面积病灶专项与五折比较','从训练集选取。每折训练 48 张、留出 12 张，未使用官方测试集。')]
def paneldata():
 a=C(W/'数据库照片归并.csv')
 assert collections.Counter(t['数据库'] for t in a)=={k:n for k,n,_,_ in datasets}
 write('00_数据库汇总.csv',[dict(数据库=k,归并后照片数=n,用途=u,说明=h)for k,n,u,h in datasets])
 p=header('DATA   /   08','实验用图　|　8 个数据库，约 3,476 张照片','覆盖项目主要训练池、开发与回查记录及历史对照。重复训练、五折和数据增强不会增加照片数。')
 for i,(s,n,u,h) in enumerate([('数据库','照片数','主要用途','划分与重复使用情况')]+datasets):
  y=204+i*110
  ImageDraw.Draw(p).rounded_rectangle((50,y,2350,y+96),radius=8,fill=('#1b3947' if i%2==0 else '#122936'))
  for j,(v,x) in enumerate(zip([s,str(n),u,h],[80,320,530,1180])):
   txt(p,x,y+31,v,30 if j<3 else 27,mint if not i or j==1 else white,j<2)
 txt(p,60,1243,'3,533 个不同源文件中另合并 57 份重编码照片。统计单位为照片，无法据此推断患者人数或单一模型训练量。',30,grey)
 save(p,'数据来源')
if __name__=='__main__':
 centers();paneldata()
