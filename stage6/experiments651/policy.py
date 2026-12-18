"""All decisions use predictions only. No ground truth, dataset keys or fold IDs."""
from disc import *
import itertools
ARMS=[''.join(a) or 'joint' for i in range(5) for a in itertools.combinations('ABCD',i)]
def network(device='cuda'):
    net=Disc()
    net.load_state_dict(torch.load(D/'disc.pt',weights_only=True,map_location='cpu'))
    return net.to(device).eval()
def box(shape,centers):
    h,w=shape
    x,y=centers[0];d=np.linalg.norm(centers[0]-centers[1])
    scale=max(w,h)
    d=float(np.clip(d,.19*scale,.42*scale))
    span=round(.42*d)
    return max(0,round(x)-span),max(0,round(y)-span),min(w,round(x)+span),min(h,round(y)+span),d
@torch.inference_mode()
def segment(net,rgb,centers):
    l,t,r,b,d=box(rgb.shape[:2],centers)
    x,y=centers[0]-[l,t]
    a=rgb[t:b,l:r]
    sm=cv2.resize(a,(S,S),interpolation=cv2.INTER_AREA)
    q=torch.from_numpy(sm).permute(2,0,1).to(next(net.parameters()).device).float()/255
    z=net(torch.stack([q,q.flip(2),q.flip(1)])).sigmoid()[:,0]
    p=((z[0]+z[1].flip(1)+z[2].flip(0))/3).cpu().numpy()
    prob=cv2.resize(p,(r-l,b-t))
    m=(prob>=.5).astype('uint8')
    n,lab,st,ct=cv2.connectedComponentsWithStats(m,connectivity=8)
    candidates=[j for j in range(1,n) if .018*d*d<st[j,4]<.32*d*d and np.linalg.norm(ct[j]-[x,y])<.15*d]
    if candidates:
        j=max(candidates,key=lambda j:st[j,4])
        return lab==j
    return np.zeros_like(m,bool)
def local_heat(heat,shape,roi):
    l,t,r,b,d=roi
    ix=((np.arange(l,r)+.5)*heat.shape[1]/shape[1]-.5).astype('f')
    iy=((np.arange(t,b)+.5)*heat.shape[0]/shape[0]-.5).astype('f')
    return cv2.remap(heat,*np.meshgrid(ix,iy),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')/255
def removals(shape,centers,od,heat,old):
    roi=box(shape,centers);l,t,r,b,d=roi
    x,y=centers[0];yy,xx=np.ogrid[t:b,l:r]
    dist=np.hypot(yy-y,xx-x)
    a=dist<=.16*d
    heat=local_heat(heat,shape,roi)
    high=old|((heat[:,:,0]>=.86)&(heat[:,:,1:].max(2)>=.55))
    empty=np.zeros_like(od)
    masks={'':empty,'A':a,'B':od,'AB':a|od}
    for loc,mask in masks.items():
        for soft in [False,True]:
            if soft:
                # C alone uses a fixed frame prior. With A/B, taper the selected contour.
                m=mask if loc else dist<=.065*max(shape)
                if m.any():
                    def dt(p): return cv2.distanceTransform(p.astype('uint8'),cv2.DIST_L2,5)
                    radius=np.sqrt(m.sum()/np.pi)
                    margin=(dt(m)-dt(~m))/radius
                    threshold=np.clip(.55+margin*1.6,0,1.01)
                    cut=heat[:,:,0]<threshold
                else:cut=empty
            else:cut=mask
            label=loc+('C' if soft else '')
            yield label or 'joint',cut
            yield label+'D',cut&~high
def apply(net,rgb,centers,heat,old,joint,arm):
    centers=np.array(centers)
    l,t,r,b,_=box(joint.shape,centers)
    od=segment(net,rgb,centers)
    cut=dict(removals(joint.shape,centers,od,heat,old[t:b,l:r]))[arm]
    result=joint.copy()
    result[t:b,l:r]&=~cut
    return result
