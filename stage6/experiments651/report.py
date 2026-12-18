from predict import *
import pandas as pd
p=pd.read_csv(D/'photos.csv')
s=pd.read_csv(D/'summary.csv')
idx=s.set_index(['group','arm'])
arms=[]
for a in ARMS:
    v=idx.loc['IDRiD',a];tj=idx.loc['TJ',a];dd=idx.loc['DDR',a];rf=idx.loc['RFMiD',a]
    arms.append({'方案':a,'视盘内剩余误报像素':int(v.od_fp),'视盘误报减少率':1-v.od_fp/285823,'老师精确率':v.precision,'老师召回率':v.recall,'老师Dice':v.dice,'TJDR Dice':tj.dice,'DDR Dice':dd.dice,'TJDR少命中块数':int(tj.missed),'DDR少命中块数':int(dd.missed),'TJDR误删像素':int(tj.removed_tp),'DDR误删像素':int(dd.removed_tp),'正常误报面积占比':rf.fp_area})
write('方案对比.csv',arms)
folds=p[p.group=='TJ'].groupby(['arm','fold']).agg(n=('id','size'),dice=('dice','mean'),recall=('recall','mean'),precision=('precision','mean'),hits=('hit','sum'),removed_tp=('removed_tp','sum'),removed_fp=('removed_fp','sum')).reset_index()
folds.to_csv(D/'folds.csv',index=False,encoding='utf-8-sig')
tr=''
for z in arms:
    name=z['方案']
    tr+=f"""<tr class="{'main' if name=='BCD' else ''}"><td>{'保护前' if name=='joint' else name}</td><td>{z['视盘误报减少率']:.2%}</td><td>{z['老师Dice']:.4f}</td><td>{z['TJDR Dice']:.4f}</td><td>{z['DDR Dice']:.4f}</td><td>{z['TJDR少命中块数']} / {z['DDR少命中块数']}</td><td>{z['TJDR误删像素']} / {z['DDR误删像素']}</td></tr>"""
cases=read(D/'gallery.json')
for z in cases:
    assert (L/'逐图'/z['id']/'centers.jpg').exists()
    for a in ARMS:assert (D/'gallery'/(z['id']+'_'+a+'.png')).exists()
html=(D/'report.template').read_text('utf8').replace('GALLERY_DATA',json.dumps(cases)).replace('TABLE_ROWS',tr)
(D/'index.html').write_text(html,encoding='utf8')
print('ready')
