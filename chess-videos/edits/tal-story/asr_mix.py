"""Whisper over a finished mix, sentence by sentence.  asr_mix.py mix.wav clips.json"""
import sys,json; sys.path.insert(0,'edits/tal-story')
import pick,voice as V,soundfile as sf
x,sr=sf.read(sys.argv[1]); x=x.mean(1); C=json.load(open(sys.argv[2])); bad=0
for k in C:
    h=V.hear(x[int(max(0,k['t']-.12)*sr):int((k['t']+k['d']+.12)*sr)])
    if pick.key(h)!=pick.key(k['text']): bad+=1; print(round(k['t'],1),k['text'],'| heard:',h)
print(len(C),'sentences,',bad,'differ')
