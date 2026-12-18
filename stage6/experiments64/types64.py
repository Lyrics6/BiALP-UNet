"""Auxiliary appearance labels. Region type follows mean logits after sigmoid, not a diagnosis."""
from common64 import *
from combine import mapping
def type_map(pred,p):
    n,z,st,_=cv2.connectedComponentsWithStats(np.uint8(pred),connectivity=8)
    yy,xx=np.where(pred)
    ii=mapping(len(pred),len(p))[yy]
    jj=mapping(pred.shape[1],p.shape[1])[xx]
    idx=z[yy,xx]
    values=p[ii,jj,1:].astype('f')/255
    # Average score over this predicted component. Area on native images.
    score=np.stack([np.bincount(idx,weights=w,minlength=n) for w in values.T],1)/st[:,4,None].clip(1)
    best=score.argmax(1)
    strength=score.max(1)
    margin=strength-np.sort(score,axis=1)[:,-2]
    chosen=np.where((strength>=.25)&(margin>=.055),best+1,0)
    chosen[0]=0
    kind=chosen[z].astype('u1')
    rows=[]
    for j in range(1,n):
        if st[j,4]<3:continue
        x,y,w,h,a=map(int,st[j])
        rows.append(dict(component=j,x=x,y=y,w=w,h=h,area=a,
                   suggestion=KINDS[chosen[j]-1] if chosen[j] else 'uncertain',
                   **{k:round(score[j,i],5) for i,k in enumerate(KINDS)}))
    return kind,rows
def save_types(dest,mask,p):
    kinds,records=type_map(mask,p)
    # 0 background, 1..4 HE SE EX MA, 5 uncertain.
    kinds[mask&(kinds==0)]=5
    img=Image.fromarray(kinds).convert('P')
    img.putpalette([0,0,0,234,79,91,115,222,230,255,197,75,174,126,255,132,146,152]+[0]*750)
    img.save(dest/'types.png')
    dump(dest/'regions.json',records)
    return kinds

