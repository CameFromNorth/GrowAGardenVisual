import sys, numpy as np, cv2, math
import stage as S, lands as L, plan as P, film as F
def rays(M,f,w,h):
    k=w/1080; x,y=np.meshgrid((np.arange(w)+.5)/k-540,(np.arange(h)+.5)/k-960)
    d=np.stack([x/f,-y/f,-np.ones_like(x)],-1); n=np.linalg.norm(d,axis=-1,keepdims=True)
    return (d/n)@np.asarray(M)[:3,:3].T, 1/n[...,0]
def tone(x,e=1.0):
    x=np.maximum(x*e,0)*.80
    return np.clip((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0,1)**(1/2.2)
def develop(path,kind,M,f,e=1.0):
    a,z=S.load(path); h,w=a.shape[:2]
    D,c=rays(M,f,w,h); sk=L.sky(kind,D).astype(np.float32)
    s=L.SKY[kind]; dist=np.where(z>1e6,0,z)/c
    hz=D.copy(); hz[...,2]=np.maximum(.015,np.abs(hz[...,2])*.3); hz/=np.linalg.norm(hz,axis=-1,keepdims=True)
    fog=L.sky(kind,hz,disc=2.0) if kind!='void' else 0
    T=np.exp(-s['fog']*np.maximum(0,dist-14))[...,None]
    al=a[...,3:4]
    rgb=a[...,:3]*T+fog*(1-T)*al+sk*(1-al)
    b=sum(cv2.GaussianBlur(np.minimum(rgb,6).astype(np.float32),(0,0),w/1080*q)*k for q,k in ((6,.05),(22,.035),(70,.03)))
    return tone(rgb*.9+b,e)
if __name__=='__main__':
    ims=[]
    for p in sys.argv[2:]:
        k,f=p.split('_'); f=int(f); M,fo=F.matrix(k,P.bt(f))
        ims.append(develop(P.OUT/'low'/f'{k}_{f:04d}.exr',P.SHOTS[k][2],M,fo))
    cv2.imwrite(sys.argv[1],(np.hstack(ims)[...,::-1]*255).astype(np.uint8))
