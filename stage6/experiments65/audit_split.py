from core65 import *
def read(r):
    x=decode(r['image'],cv2.IMREAD_REDUCED_GRAYSCALE_8)
    a=cv2.resize(x,(160,160),interpolation=cv2.INTER_AREA).astype('f')
    # Remove the common FOV border and slow illumination gradients.
    a=a[48:-48,48:-48]
    a=a-cv2.GaussianBlur(a,(0,0),1.5)
    a=np.clip(a,-9,9)
    return a/max(.001,np.linalg.norm(a))
if __name__=='__main__':
    rows=TRAIN+TEST65[60:]
    with ThreadPoolExecutor(4) as pool:
        bank=np.stack(list(pool.map(read,rows)))
    assert len(bank)==591
    # Include mirrors and 180-degree rotations. This is not a patient identity check.
    reference=bank[:len(TRAIN)].reshape(len(TRAIN),-1)
    scores=np.stack([reference@a.reshape(len(rows),-1).T for a in [bank,bank[:,:,::-1],bank[:,::-1],bank[:,::-1,::-1]]]).max(0)
    out=[]
    for i,r in enumerate(rows):
        if r['role'] in ['fit','cal']:continue
        s=scores[:,i].copy()
        if r['fold']:s[[j for j,b in enumerate(TRAIN) if b['fold']==r['fold']]]=-1
        j=int(s.argmax())
        out.append(dict(id=r['key'],role=r['role'],closest=TRAIN[j]['key'],score=float(s[j])))
    write(D/'similarity.csv',out)
    print(sorted(out,key=lambda x:-x['score'])[:3])

