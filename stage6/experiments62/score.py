"""Exact native counts via aggregation of full-resolution pixels into nearest score cells."""
from prepare import *
import sys,collections
from predict import SCORES,BUDGETS,tag,release_arms,mask,sources

def prediction_values(r,arm):
    folder=SCORES/tag(arm)
    rec=get(folder/'done.json')
    assert rec['code']==sha(H/'predict.py') and rec['design']==sha(H/'design.json')
    split=str(r['fold'] if 'A' in arm else 0) if r['role']=='TJ' else 'ensemble'
    cuts=rec['thresholds'][split]['cuts']
    score=np.load(folder/(r['key']+'.npy'))
    return score,cuts
def reference(r):
    folder=BASE if r['role']=='TJ' else ROOT/'closure57'
    d=folder/'runs'/r['key']
    base=mask_at(d/'stable_native.png')
    field=mask_at(d/'field.png')
    assert not (base&~field).any()
    gt=np.zeros_like(base)
    labels={}
    if r['role']=='TJ':
        with Image.open(r['ann']) as im:a=np.array(im)
        gt=a>0
        labels={'HE':a==2,'SE':a==4}
    elif r['role']=='ddr':
        for k,path in r['ann'].items():
            m=mask_at(path);gt|=m
            if k in ('HE','SE'):labels[k]=m
    return base,field,gt,labels

def mapping(n,small):
    return ((2*np.arange(n,dtype=np.int64)+1)*small//(2*n)).astype('i4')
def guard(score,cuts,box,base,field):
    # Restrict new isolated weak components, then bound the added native area per image.
    l,t,ww,hh=box
    loose=mask(score,cuts[2],box)
    high=mask(score,cuts[0],box)
    n,z,stats,_=cv2.connectedComponentsWithStats(loose,connectivity=8)
    ey=mapping(base.shape[0],hh);ex=mapping(base.shape[1],ww)
    iy=ey*ww
    by,bx=base.nonzero()
    old=np.bincount(iy[by]+ex[bx],minlength=hh*ww)
    actual=(np.bincount(ey)[:,None]*np.bincount(ex)[None,:]).ravel()
    overlap=np.bincount(z.ravel(),weights=old,minlength=n)
    area=np.bincount(z.ravel(),weights=actual,minlength=n)
    supported=(overlap>=.005*area)&(overlap>=5)
    supported[0]=False
    active=supported[z]|(high>0)
    cap=int(1.25*base.sum()+.0005*field.sum())
    ids=np.flatnonzero(active)
    size=actual-old
    if size[ids].sum()>cap:
        priority=score[t:t+hh,l:l+ww].ravel()[ids].astype('i4')+supported[z.ravel()[ids]]*700
        order=ids[np.argsort(-priority,kind='stable')]
        active.ravel()[order[np.cumsum(size[order])>cap]]=False
    assert not np.any(active & (loose==0))
    return active
def evaluate(r,arms,guarded=False):
    key=r['key'];group=r['role']
    base,field,gt,labels=reference(r)
    h,w=base.shape
    meta=get(CACHE/(key+'.json'))
    l,t,ww,hh=meta['box']
    assert meta['shape']==[h,w] and gt.shape==(h,w)
    ey=mapping(h,hh);ex=mapping(w,ww)
    cell_count=(np.bincount(ey)[:,None]*np.bincount(ex)[None,:]).ravel()
    iy=ey*ww
    def counts(m):
        y,x=m.nonzero()
        return np.bincount(iy[y]+ex[x],minlength=hh*ww)
    t0=int(np.count_nonzero(base & gt));p0=int(base.sum());g0=int(gt.sum())
    f0=int(field.sum())
    tp=counts(gt&~base)
    fp=cell_count-counts(gt|base)
    assert fp.min()>=0 and tp.sum()==g0-t0
    extra_out=counts(~field&~base&~gt)
    blocks=[]
    for kind,m in labels.items():
        n,z,stats,_=cv2.connectedComponentsWithStats(np.uint8(m),connectivity=8)
        for j in np.flatnonzero(stats[1:,4]>math.pi*(25*max(h,w)/960)**2)+1:
            x,y,bw,bh,area=map(int,stats[j])
            rect=np.s_[y:y+bh,x:x+bw]
            core=z[rect]==j
            hit=int(base[rect][core].sum())
            a,b=np.where(core&~base[rect])
            cells,weights=np.unique(iy[a+y]+ex[b+x],return_counts=True)
            blocks.append((kind,int(j),area,hit,cells,weights))
        del z
    rows=[];pieces=[]
    def record(method,budget,extra,threshold):
        if extra is None:
            add_t=add_f=out=0
        else:
            active=extra.nonzero()[0]
            add_t=int(tp[active].sum());add_f=int(fp[active].sum());out=int(extra_out[active].sum())
        total=t0+add_t
        predicted=p0+add_t+add_f
        row=dict(group=group,id=key,fold=r['fold'],arm=method,budget=budget,threshold=threshold,
               gt=g0,field=f0,pred=predicted,tp=total,fp=predicted-total,added_tp=add_t,added_fp=add_f,
               added_fp_outside=out,fp_area=(predicted-total)/f0,added_fp_area=add_f/f0,
               fp_full_image=(predicted-total)/(w*h),dice=2*total/max(1,g0+predicted),precision=total/max(1,predicted),recall=total/max(1,g0))
        rows.append(row)
        for kind,j,area,hit,cells,weights in blocks:
            gain=int(weights[extra[cells]>0].sum()) if extra is not None else 0
            pieces.append(dict(group=group,id=key,fold=r['fold'],arm=method,budget=budget,kind=kind,index=j,
                area=area,hit=hit+gain,new_pixels=gain,coverage=(hit+gain)/area,missed=int(hit+gain==0),
                ge10=int(10*(hit+gain)>=area),ge25=int(4*(hit+gain)>=area),ge50=int(2*(hit+gain)>=area)))
    record('5.6',0,None,-1)
    for arm in arms:
        score,cuts=prediction_values(r,arm)
        if guarded:
            pred=guard(score,cuts,meta['box'],base,field)
            record(tag(arm),.004,pred.ravel(),cuts[2])
            continue
        for budget,cut in zip(BUDGETS,cuts):
            pred=mask(score,cut,meta['box'])
            record(tag(arm),budget,pred.ravel(),cut)
    return rows,pieces
def mean(v,key):return sum(a[key] for a in v)/len(v)
def summarize(rows,pieces):
    out=[]
    for group in ('TJ','ddr','normal'):
        photos=[r for r in rows if r['group']==group]
        keys=list(dict.fromkeys((a['arm'],a['budget']) for a in photos))
        for arm,budget in keys:
            x=[r for r in photos if r['arm']==arm and r['budget']==budget]
            res=dict(group=group,arm=arm,budget=budget,n=len(x))
            for c in ('dice','precision','recall','fp_area','added_fp_area','fp_full_image'):
                res[c]=mean(x,c)
            for c in ('gt','tp','fp','added_tp','added_fp','added_fp_outside'):
                res[c]=sum(r[c] for r in x)
            res['gain_precision']=res['added_tp']/max(1,res['added_tp']+res['added_fp'])
            for k in ['HE','SE','all']:
                parts=[r for r in pieces if r['group']==group and r['arm']==arm and r['budget']==budget and (k=='all' or r['kind']==k)]
                if not parts:continue
                res[k+'_n']=len(parts)
                for z in ['missed','ge10','ge25','ge50','area','hit']:
                    res[k+'_'+z]=sum(r[z] for r in parts)
                res[k+'_coverage']=res[k+'_hit']/res[k+'_area']
                res[k+'_mean']=mean(parts,'coverage')
                res[k+'_median']=float(np.median([r['coverage'] for r in parts]))
            out.append(res)
    return out
def main():
    selected=release_arms()
    if '--available' in sys.argv:selected=[a for a in selected if (SCORES/tag(a)/'done.json').exists()]
    cases=[r for r in sources() if r['role']!='cal']
    if '--tj' in sys.argv:cases=[r for r in cases if r['role']=='TJ']
    guarded='--guard' in sys.argv
    print('scoring',len(cases),selected,'guard',guarded)
    start=time.monotonic()
    rows=[];pieces=[]
    with ThreadPoolExecutor(3) as ex:
        for i,(a,b) in enumerate(ex.map(lambda r:evaluate(r,selected,guarded),cases),1):
            rows.extend(a);pieces.extend(b)
            if i%20==0:print(i,round(time.monotonic()-start,2),flush=True)
    prior={r['id']:r for r in table(BASE/'photos.csv')}
    lookup={(r['id'],r['kind'],int(r['index'])):r for r in table(BASE/'lesions.csv')}
    for r in rows:
        if r['arm']=='5.6' and r['group']=='TJ':
            assert all(int(prior[r['id']][k])==r[k] for k in ('tp','fp','pred','gt')),r
    for r in pieces:
        if r['arm']=='5.6' and r['group']=='TJ':
            v=lookup[r['id'],r['kind'],r['index']]
            assert int(v['area'])==r['area'] and int(v['hit'])==r['hit']
    final=len(selected)==16 and len(cases)==96
    s=summarize(rows,pieces)
    if final:
        count=17 if guarded else 49
        assert len(rows)==96*count and len([b for b in pieces if b['group']=='TJ'])==100*count
        output=H/'guard' if guarded else H
        output.mkdir(exist_ok=True)
        write(output/'photos.csv',rows)
        write(output/'blocks.csv',pieces)
        write(output/'summary.csv',s)
        dump(output/'scores.json',s)
    else:dump(H/'partial.json',s)
    for a in s:
        if a['group']=='TJ' and a['budget'] in (0,.002):
            print(a['arm'],'rec prec dice',*[round(a[k],4) for k in ('recall','precision','dice')],'miss',a['HE_missed'],a['SE_missed'],'coverage',round(a['HE_coverage'],4),round(a['SE_coverage'],4),'ge25',a['all_ge25'])
if __name__=='__main__':main()
