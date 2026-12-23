"""Song measurement: beat period + phase from onset energy, then energy per beat."""
import numpy as np, librosa, sys, os
P=os.path.join(os.path.dirname(__file__),"../../music_in/discord-remix-eurobeat-brony.mp3")
y,sr=librosa.load(P,sr=44100,mono=True)
H=128
S=np.abs(librosa.stft(y,n_fft=1024,hop_length=H))**2
f=librosa.fft_frequencies(sr=sr,n_fft=1024)
def flux(lo,hi):
    m=(f>=lo)&(f<hi); L=np.log1p(1e2*S[m]); d=np.maximum(0,np.diff(L,axis=1,prepend=L[:,:1])).sum(0)
    return d/d.std()
low=flux(20,160); full=flux(20,16000)
t=np.arange(S.shape[1])*H/sr
np.savez("/home/user/GrowAGardenVisual/chess-videos/build/edits/pawn-race/song.npz",low=low,full=full,t=t)
def comb(env,a,b,Ps):
    m=(t>=a)&(t<b); tt=t[m]; e=env[m]-env[m].mean(); r=[]
    for p in Ps:
        r.append(abs((e*np.exp(-2j*np.pi*tt/p)).sum())/len(e))
    return np.array(r)
Ps=np.arange(0.25,1.2,0.0002)
for (a,b) in [(8,60),(65,97),(100,150),(8,180)]:
    for n,e in (("low",low),("full",full)):
        r=comb(e,a,b,Ps); idx=[i for i in range(1,len(r)-1) if r[i]>r[i-1] and r[i]>=r[i+1]]
        idx=sorted(idx,key=lambda i:-r[i])[:6]
        print(a,b,n,[(round(Ps[i],4),round(r[i],3)) for i in idx])
