"""Beat times and level of the song window (run once; result is pasted into plan.py)."""
import sys, numpy as np, librosa, json
y,sr=librosa.load(sys.argv[1],sr=22050,mono=True)
hop=128
S=np.abs(librosa.stft(y,n_fft=1024,hop_length=hop))
low=librosa.onset.onset_strength(sr=sr,S=librosa.power_to_db(S[:12]**2,ref=np.max),hop_length=hop)
full=librosa.onset.onset_strength(y=y,sr=sr,hop_length=hop)
env=full/full.max()
t=np.arange(len(env))*hop/sr
# local fit of phase and period in windows
def score(T,ph,a,b):
    k=np.arange(np.ceil((a-ph)/T),np.floor((b-ph)/T))
    return np.interp(ph+k*T,t,env).mean()
for a,b in [(5,60),(60,100),(75,125),(100,125),(143,180),(5,180)]:
    best=max(((score(T,ph,a,b),T,ph) for T in np.arange(.3870,.3900,.00005) for ph in np.arange(0,.39,.008)))
    print((a,b),'score %.4f T %.5f ph %.3f'%best, 'phase at 100s: %.3f'%((100-best[2])%best[1]))
rms=librosa.feature.rms(y=y,frame_length=2048,hop_length=hop)[0]
db=20*np.log10(rms+1e-9)
for s in np.arange(60,183,.5):
    i=int(s*sr/hop);j=int((s+.5)*sr/hop)
    print('%.1f:%.0f/%.2f'%(s,db[i:j].mean(),env[i:j].max()),end='  ')
print()
on=librosa.onset.onset_detect(onset_envelope=full,sr=sr,hop_length=hop,units='time',backtrack=False,delta=.05)
print('onsets 122-150',np.round(on[(on>122)&(on<150)],2))
