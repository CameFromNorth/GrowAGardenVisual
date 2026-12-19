"""Text-to-speech backends.

Every backend implements ``synthesize(text) -> Path`` (a mono 16-bit WAV file).
Results are cached in ``build/tts_cache/`` keyed by a hash of
(backend id, voice, text, speed), so re-rendering a script only synthesizes
beats whose ``say`` text changed.

To plug in another provider (cloud TTS, a different local model, recorded
human voice-over …) subclass :class:`TTSBackend`, implement ``_synth_to``
and register it in :data:`BACKENDS`; then select it with the script-level
``"voice"`` object or the ``--voice`` CLI flag of ``tools/render.py``.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor"
CACHE = ROOT / "build" / "tts_cache"

PIPER_VOICES = {
    # name -> model directory inside vendor/tts
    "fahrettin": "vits-piper-tr_TR-fahrettin-medium",
    "fettah": "vits-piper-tr_TR-fettah-medium",
    "dfki": "vits-piper-tr_TR-dfki-medium",  # CC BY-NC-SA data: non-commercial only
}
DEFAULT_VOICE = "fettah"
DEFAULT_SPEED = 1.1


class TTSBackend:
    backend_id = "base"
    CACHE_VERSION = 2   # bump when post-processing changes

    def __init__(self, voice: str, speed: float = 1.0):
        self.voice = voice
        self.speed = speed

    def cache_key(self, text: str) -> str:
        h = hashlib.sha1(json.dumps([self.backend_id, self.CACHE_VERSION, self.voice, round(self.speed, 3), text],
                                    ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
        return f"{self.backend_id}_{self.voice}_{h}.wav"

    def synthesize(self, text: str) -> Path:
        CACHE.mkdir(parents=True, exist_ok=True)
        out = CACHE / self.cache_key(text)
        if not out.exists():
            # unique temp name + atomic rename: several renders may synthesize the same line at once
            import tempfile
            fd, tmp = tempfile.mkstemp(prefix=out.stem + ".", suffix=".tmp.wav", dir=CACHE)
            os.close(fd)
            try:
                self._synth_to(text, Path(tmp))
                try:
                    os.link(tmp, out)       # create-if-absent: the first finished take wins, so every
                except FileExistsError:     # process (and asr_check) uses the very same audio
                    pass
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        return out

    def replace_cached(self, text: str, wav: Path) -> None:
        """Install `wav` as the cached take for `text` (used by asr_check --retake)."""
        out = CACHE / self.cache_key(text)
        os.replace(wav, out)

    def _synth_to(self, text: str, path: Path) -> None:  # pragma: no cover
        raise NotImplementedError


class PiperSherpaTTS(TTSBackend):
    """Local Piper (VITS) voice run through sherpa-onnx."""

    backend_id = "piper"
    _lock = threading.Lock()
    _engines: dict = {}

    def _engine(self):
        import sherpa_onnx
        with self._lock:
            if self.voice not in self._engines:
                d = VENDOR / "tts" / PIPER_VOICES[self.voice]
                onnx = next(d.glob("*.onnx"))
                cfg = sherpa_onnx.OfflineTtsConfig(
                    model=sherpa_onnx.OfflineTtsModelConfig(
                        vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                            model=str(onnx), tokens=str(d / "tokens.txt"),
                            data_dir=str(d / "espeak-ng-data"),
                            noise_scale=0.6, noise_scale_w=0.7, length_scale=1.0),
                        num_threads=int(os.environ.get("CHESS_TTS_THREADS", "2")), provider="cpu"),
                    max_num_sentences=1)
                self._engines[self.voice] = sherpa_onnx.OfflineTts(cfg)
            return self._engines[self.voice]

    def _synth_to(self, text: str, path: Path) -> None:
        tts = self._engine()
        audio = tts.generate(text, sid=0, speed=self.speed)
        samples = np.asarray(audio.samples, dtype=np.float32)
        samples = trim_silence(samples, audio.sample_rate)
        sf.write(str(path), samples, audio.sample_rate, subtype="PCM_16")


def trim_silence(x: np.ndarray, sr: int, thresh_db: float = -58.0, keep: float = 0.07) -> np.ndarray:
    """Trim leading/trailing silence, keeping a few ms of margin."""
    if len(x) == 0:
        return x
    win = max(1, int(sr * 0.01))
    n = len(x) // win
    if n == 0:
        return x
    rms = np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    idx = np.nonzero(db > thresh_db)[0]
    if len(idx) == 0:
        return x
    a = max(0, idx[0] * win - int(keep * sr))
    b = min(len(x), (idx[-1] + 1) * win + int(keep * sr))
    return x[a:b]


BACKENDS = {"piper": PiperSherpaTTS}


def get_backend(spec: dict | str | None = None) -> TTSBackend:
    """spec: None | "voice" | {"backend": "piper", "voice": "fahrettin", "speed": 1.08}"""
    if spec is None:
        spec = {}
    if isinstance(spec, str):
        spec = {"voice": spec}
    backend = spec.get("backend", "piper")
    voice = spec.get("voice", DEFAULT_VOICE)
    speed = float(spec.get("speed", DEFAULT_SPEED))
    return BACKENDS[backend](voice, speed)


def synthesize(text: str, spec: dict | str | None = None) -> Path:
    return get_backend(spec).synthesize(text)
