"""Measures the beats of the stretch (the table BEATS in plan.py): rise of the level in five bands, joined by a beat tracker.  Prints beat, second, strength per band."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import types,subprocess
class plan:
  @staticmethod
  def song():
    q=subprocess.run(['ffmpeg','-v','error','-i','music_in/high-hopes-sped-up.mp3','-ar','48000','-ac','2','-f','f32le','-'],capture_output=True,check=True).stdout
    return np.frombuffer(q,np.float32).reshape(-1,2).astype(np.float64)
from scipy.signal import butter,sosfiltfilt,find_peaks
sr=48000
y=plan.song().mean(1)
A=118.;y=y[int(A*sr):]
def lev(lo,hi,ms):
    x=sosfiltfilt(butter(2,[lo,hi],"bandpass",fs=sr,output="sos"),y)**2
    n=int(ms*48);c=np.convolve(x,np.ones(n)/n,"same")[::48]
    return 10*np.log10(c+1e-6)
bands=dict(kick=(35,120,16),low=(120,400,8),mid=(500,2500,6),snare=(1500,6000,5),hat=(6000,14000,4))
L={k:lev(*v) for k,v in bands.items()}
def rise(q,d): r=np.zeros_like(q);r[d:-d]=q[2*d:]-q[:-2*d];return np.maximum(0,r)
R={k:rise(v,{'kick':10,'low':8}.get(k,6)) for k,v in L.items()}
N={k:v/v.std() for k,v in R.items()}
o=1.0*N['kick']+.7*N['low']+.6*N['mid']+1.*N['snare']+.6*N['hat']
o=np.convolve(o,np.hanning(15)/7,'same')
P=332.6;n=len(o);sc=np.zeros(n);bk=-np.ones(n,int);ks=np.arange(300,366);pen=-500*np.log(ks/P)**2
for i in range(n):
    c=i-ks;v=np.where(c>=0,sc[np.maximum(c,0)],0)+pen;j=v.argmax();sc[i]=o[i]+v[j];bk[i]=c[j]
i=52600-400+sc[52200:52600].argmax();b=[]
while i>=0:b.append(i);i=bk[i]
b=b[::-1]
for k,i in enumerate(b):
    if i/1000+A<124: continue
    w=slice(max(0,i-35),i+36)
    print(k,"%.3f d%d"%(A+i/1000,i-b[k-1])," ".join("%s %4.1f@%+3d"%(q[:2],R[q][w].max(),R[q][w].argmax()-35) for q in R),"o %.1f"%o[w].max(),"#"*int(o[w].max()*1.5))
pk=find_peaks(o,height=6.5,distance=80)[0]
print([(round(A+p/1000,2),round(o[p],1)) for p in pk])
