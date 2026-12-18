"""Exploratory recall candidates. No refitting; only OOF source scores on TJDR."""
from score import *
VOTES=['ABD','ABCD','AD','BD','D','BCD']
CANDIDATES=['vote','large','strict','wide','support','sparse','balanced','recall','size35','size50','size65']
def merge(scores,box,old,field):
    l,t,w,h=box
    size=old.shape
    pri=cv2.resize(old.astype('f'),(w,h),interpolation=cv2.INTER_AREA)
    q=np.stack([(s[t:t+h,l:l+w].astype('f')-cuts[2])/max(1,cuts[0]-cuts[2]) for s,cuts in scores])
    n=(q>=0).sum(0);pos=(q[:3]>=0).sum(0)
    agree=(n>=3)|(pos>=2)
    peak=(q>.65).sum(0)
    broad=(n>=2)|(q[:3].max(0)>.35)
    def select(mask,min_area,high):
        count,z,stats,_=cv2.connectedComponentsWithStats(np.uint8(mask),connectivity=8)
        area=stats[:,4]
        density=np.bincount(z.ravel(),weights=pri.ravel(),minlength=count)/area
        cert=np.bincount(z.ravel(),weights=(peak>=2).ravel(),minlength=count)
        support=np.bincount(z.ravel(),weights=agree.ravel(),minlength=count)
        mix=np.bincount(z.ravel(),weights=(pos>0).ravel(),minlength=count)
        eligible=(area>=min_area)&(support>=min_area*.35)&((mix>=area*.15)|(density>.012))
        eligible&=(cert>=.04*area)|(density>=.02)|(support>.8*area)
        eligible&=(area<512**2*.021)|(density>=.025)
        if high:eligible&=(density>=.005)|(cert>=.30*area)
        eligible[0]=False
        return np.uint8(eligible[z])
    vote=select(agree,65,False)
    n,z,stats,_=cv2.connectedComponentsWithStats(vote,connectivity=8)
    area=stats[:,4]
    density=np.bincount(z.ravel(),weights=pri.ravel(),minlength=n)/area
    support=np.uint8(vote & (density[z]>=.02))
    frac=old.sum()/field.sum()
    def gated(cut):
        if frac<cut:return support
        return vote
    def diameter(d):
        # Bootstrap a distant detection only for a sufficiently large compact core.
        core=cv2.erode(vote,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
        solid=np.bincount(z.ravel(),weights=core.ravel(),minlength=n)
        large=(area>=np.pi*(d*512/1920)**2)&(solid>=.12*area)&(area<.015*512**2)
        if frac<.0025:return support
        return support|(vote & np.uint8(large[z]))
    return {'vote':vote,'large':select(broad,160,False),
            'strict':select(broad,160,True),'wide':select(broad,65,False),
            'support':support,'sparse':gated(.01),'balanced':gated(.005),'recall':gated(.0025),
            **{'size'+str(d):diameter(d) for d in (35,50,65)}}
def propose(r,old,field):
    return merge([prediction_values(r,k) for k in VOTES],get(CACHE/(r['key']+'.json'))['box'],old,field)
def native(a,shape):
    return a[mapping(shape[0],a.shape[0])[:,None],mapping(shape[1],a.shape[1])[None,:]]>0
def run_case(r):
    old,field,gt,labels=reference(r)
    candidates=propose(r,old,field)
    rows=[];blocks=[]
    p0=int(old.sum());t0=int(gt[old].sum());g=int(gt.sum());f=int(field.sum())
    key=r['key'];group=r['role']
    roi=[]
    for kind,m in labels.items():
        n,z,st,_=cv2.connectedComponentsWithStats(np.uint8(m),connectivity=8)
        for j in np.flatnonzero(st[1:,4]>math.pi*(25*max(m.shape)/960)**2)+1:
            x,y,w,h,area=map(int,st[j])
            rect=np.s_[y:y+h,x:x+w]
            core=z[rect]==j
            roi.append((kind,int(j),area,rect,core,int(old[rect][core].sum())))
        del z
    for arm,coarse in candidates.items():
        p=old|native(coarse,old.shape)
        a=int(p.sum());hit=int(gt[p].sum());fp=a-hit;dfp=fp-(p0-t0)
        assert (hit>=t0 and dfp>=0)
        rows.append(dict(group=group,id=key,fold=r['fold'],arm=arm,budget=.004,gt=g,field=f,pred=a,tp=hit,fp=fp,added_tp=hit-t0,added_fp=dfp,
                         added_fp_outside=int((p&~gt&~field).sum()),fp_area=fp/f,added_fp_area=dfp/f,fp_full_image=fp/old.size,
                         dice=2*hit/max(1,g+a),precision=hit/max(a,1),recall=hit/max(g,1)))
        for kind,j,area,rect,core,before in roi:
            u=int(p[rect][core].sum())
            blocks.append(dict(group=group,id=key,fold=r['fold'],arm=arm,budget=.004,kind=kind,index=j,area=area,hit=u,new_pixels=u-before,coverage=u/area,missed=int(u==0),ge10=int(10*u>=area),ge25=int(4*u>=area),ge50=int(2*u>=area)))
    return rows,blocks
if __name__=='__main__':
    dest=H/'combine'
    dest.mkdir(exist_ok=True)
    rows=[];blocks=[]
    with ThreadPoolExecutor(3) as ex:
        for a,b in ex.map(run_case,[r for r in sources() if r['role']!='cal']):
            rows+=a;blocks+=b
    assert len(rows)==96*len(CANDIDATES)
    s=summarize(rows,blocks)
    write(dest/'photos.csv',rows)
    write(dest/'blocks.csv',blocks)
    write(dest/'summary.csv',s)
    dump(dest/'scores.json',s)
    for r in s:print(r['group'],r['arm'],*[round(r[k]*100,2) for k in ['recall','precision','dice','fp_area']],r.get('all_missed'),r.get('all_ge25'),r.get('HE_coverage'),r.get('SE_coverage'))
