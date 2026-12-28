"""Real beat times: DP beat tracker on a percussive onset envelope, then each beat snapped to the local onset peak."""
import librosa,numpy as np,json
from scipy.signal import butter,sosfiltfilt
y,sr=librosa.load('music_in/i-will-survive.mp3',sr=44100,duration=80)
H=128
def env(lo,hi):
    x=sosfiltfilt(butter(4,[lo,hi],'band',fs=sr,output='sos'),y)
    return librosa.onset.onset_strength(y=x,sr=sr,hop_length=H,n_fft=1024,n_mels=40,fmin=lo,fmax=hi,lag=2,max_size=1)
full=librosa.onset.onset_strength(y=y,sr=sr,hop_length=H,n_fft=1024,lag=2)
kick=env(35,130);snare=env(1500,9000)
t=np.arange(len(full))*H/sr
n=lambda e:e/np.percentile(e[int(6*sr/H):],99)
full,kick,snare=map(n,(full,kick,snare))
mix=full+kick+snare
# precise time of band entry from sample RMS
r=np.sqrt(np.convolve(y**2,np.ones(220)/220,'same'));i=int(5.3*sr)
print('entry',[(round(j/sr,4),round(20*np.log10(r[j]+1e-9),1)) for j in range(i,i+int(.7*sr),441)])
i0=int(5.5*sr/H)
tp,b=librosa.beat.beat_track(onset_envelope=mix[i0:],sr=sr,hop_length=H,start_bpm=119,units='frames',tightness=300,trim=False)
b=b+i0;print('tempo',tp)
out=[]
for f in b:
    w=int(.045*sr/H);a=max(0,f-w);seg=mix[a:f+w+1];k=a+int(seg.argmax())
    out.append((t[k] if seg.max()>.5 else t[f],kick[a:f+w+1].max(),snare[a:f+w+1].max(),full[a:f+w+1].max()))
o=np.array(out)
for i,(x,k,s,f) in enumerate(o[:100]): print(i,round(x,3),'d',round(x-o[i-1][0],3) if i else '', 'K%.1f S%.1f F%.1f'%(k,s,f))
json.dump([round(float(x),4) for x in o[:,0]],open('build/edits/disco-king/beats.json','w'))
