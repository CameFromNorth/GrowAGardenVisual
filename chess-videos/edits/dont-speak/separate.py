"""Splits the song into the singer and the band (UVR-MDX-NET-Voc_FT, run on this machine with sherpa-onnx), so that drum strokes and sung lines can be measured one without the other.

Writes build/edits/dont-speak/band.flac and voice.flac (22 kHz mono, only for measuring, never heard in the film).  Model file:
https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/UVR-MDX-NET-Voc_FT.onnx        separate.py <model.onnx>"""
import sys
from pathlib import Path

import librosa
import numpy as np
import sherpa_onnx as so
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P                                        # noqa: E402

c = so.OfflineSourceSeparationConfig(model=so.OfflineSourceSeparationModelConfig(uvr=so.OfflineSourceSeparationUvrModelConfig(model=sys.argv[1]), num_threads=3))
y, _ = librosa.load(str(P.SONG), sr=44100, mono=False)
r = so.OfflineSourceSeparation(c).process(sample_rate=44100, samples=np.ascontiguousarray(y.astype(np.float32)))
for name, st in zip(("voice", "band"), r.stems):
    sf.write(str(P.BUILD / f"{name}.flac"), librosa.resample(np.asarray(st.data).mean(0), orig_sr=r.sample_rate, target_sr=22050), 22050)
