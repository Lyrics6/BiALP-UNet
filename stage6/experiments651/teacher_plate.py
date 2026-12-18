"""Build the three-case course comparison from the fixed native outputs."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'teacher65'))
from panels import *
def main():
 rows=[r for r in C(here/'photos.csv') if r['group']=='IDRiD']
 measures={(r['id'],r['arm']):r for r in rows}
 pairs=[]
 for a in J(here/'gallery.json'):
  k=a['id']
  joint=measures[k,'joint'];bcd=measures[k,'BCD']
  for key in ['tp','fp','hit','dice','precision','recall']:
   assert abs(float(bcd[key])-J(W/'逐图'/k/'scores.json')[key])<1e-10
  pairs.append(dict(image=k,disc_fp65=joint['od_fp'],disc_fp651=bcd['od_fp'],total_fp_removed=bcd['removed_fp'],tp_removed=bcd['removed_tp'],dice65=joint['dice'],dice651=bcd['dice']))
 write('05_视盘误报与整图对照.csv',pairs)
 p=header('6.5.1   /   BCD','拓展任务　|　用视盘轮廓减少误报','按视盘内误报像素数选取原版最高的三张。青线为人工视盘边界，粉色为误报。白色亮区以原图为准。')
 for j,name in enumerate(['老师图号','原图局部','6.5 均衡融合','6.5.1 视盘保护','盘内误报减少']):
  txt(p,[80,480,1020,1550,2010][j],200,name,34,mint,True)
 for j,a in enumerate(J(here/'gallery.json')[:3]):
  k=a['id'];x=a['l'];y=a['t'];h=a['height'];w=a['width'];row=273+j*312
  with Image.open(source(k)) as photo:raw=photo.crop((x,y,x+w,y+h)).convert('RGBA')
  txt(p,77,row+117,k,41,white,True)
  for col,arm in enumerate(['','joint','BCD']):
   image=Image.alpha_composite(raw,Image.open(here/'gallery'/(k+'_'+arm+'.png')).convert('RGBA')) if arm else raw
   paste(p,image,344+555*col,row,434,286)
  v=a['m'];txt(p,2040,row+80,f"{1-v['BCD']/v['joint']:.2%}",46,mint,True)
  txt(p,1985,row+157,f"{v['joint']:,} → {v['BCD']:,} px",31,white)
 txt(p,66,1245,'全部 15 张图的视盘内误报减少 74.43%，全图误报减少 4.31%。已命中的 2,646 个标注块全部保留。',33,white,True)
 save(p,'视盘误报抑制')
if __name__=='__main__':main()
