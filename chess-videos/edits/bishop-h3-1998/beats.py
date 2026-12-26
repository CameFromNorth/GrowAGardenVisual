"""Measures the beats of the end of the song (the table BEATS in plan.py; film beat 0 is line 59): onsets of bass drum, snare and hats, joined by a beat tracker.  Run from the project root."""
import librosa,numpy as np
from scipy.signal import butter,sosfiltfilt
sr=22050;hop=64;A=140.0
y,_=librosa.load("music_in/another-love-sped-up.mp3",sr=sr,offset=A,duration=64)
def lv(a,b):
    x=sosfiltfilt(butter(3,[a,b],'band',fs=sr,output='sos'),y); return x
print("sec rms full / bass")
bb=lv(35,140)
for s in range(int(len(y)/sr)): 
    q=slice(s*sr,(s+1)*sr); print(int(A+s),"%.1f/%.1f"%(10*np.log10(np.mean(y[q]**2)+1e-9),10*np.log10(np.mean(bb[q]**2)+1e-9)),end="  ")
def env(a,b):
    x=lv(a,b);e=np.sqrt(np.convolve(x**2,np.ones(220)/220,'same')[::hop]);l=np.log10(e+1e-4);d=np.r_[np.zeros(3),l[3:]-l[:-3]];return np.maximum(d,0)*e/e.mean()
bands={n:env(*r) for n,r in dict(kick=(35,130),snare=(1200,4500),hat=(5000,10000)).items()}
for k in bands:bands[k]/=bands[k].std()
o=bands["kick"]+bands["snare"]+.3*bands["hat"];o=np.convolve(o,np.hanning(9)/4.5,'same')
t=A+np.arange(len(o))*hop/sr
P=60/148.32*sr/hop;n=len(o);sc=np.zeros(n);bk=-np.ones(n,int)
ks=np.arange(int(P*.9),int(P*1.1)+1);pen=-600*(np.log(ks/P))**2
for i in range(n):
    c=i-ks;v=np.where(c>=0,sc[np.maximum(c,0)],0)+pen;j=v.argmax();sc[i]=o[i]+v[j];bk[i]=c[j]
i=min(n-1,int((197-A)*sr/hop));b=[]
while i>=0:b.append(i);i=bk[i]
b=np.array(b[::-1]);T=t[b];print("\nmedian",np.median(np.diff(T)))
w=int(.05*sr/hop)
for k,i in enumerate(b):
    f=lambda q,c:q[max(0,c-w):c+w].max();h=i+int(P/2)
    print(k,"%.3f"%T[k],"d %.0f"%(1000*(T[k]-T[k-1]) if k else 0)," ".join("%s %.1f"%(m,f(q,i)) for m,q in bands.items()),"| half"," ".join("%.1f"%f(q,min(h,n-1)) for q in bands.values()))
