"""PC-side mel: numpy port of EdgeInstant RunningWhisper (whisper 128-mel, running floor)."""
import numpy as np

RATE = 16000
N_FFT = 400
HOP = 160
BLOCK = RATE // HOP  # 100 mel frames per second
_FILTERS = None


def load_filters(path):
    global _FILTERS
    _FILTERS = np.load(path).astype(np.float32)  # (201, 128)


def mel_from_wave(wav16k):
    """wav16k: float32 [-1,1] mono 16 kHz -> log-mel (128, F) float32."""
    f = _FILTERS
    n = len(wav16k)
    pad = N_FFT // 2
    w = np.hanning(N_FFT + 1)[:N_FFT].astype(np.float32)  # torch periodic hann
    wave = np.pad(wav16k, pad, mode="reflect")
    frames = n // HOP + 1
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    seg = wave[idx] * w
    spec = np.abs(np.fft.rfft(seg, axis=-1))  # (frames, 201)
    power = spec ** 2
    power = power[:-1].T  # (201, frames-1)
    mel = f.T @ power  # (128, F)
    mel = np.maximum(mel, 1e-10)
    logs = np.log10(mel)
    F = logs.shape[1]
    blocks = (F + BLOCK - 1) // BLOCK
    peak = logs.max(axis=0)  # per-frame max across mel bins
    peak = np.pad(peak, (0, blocks * BLOCK - F), constant_values=-1e9)
    peak = peak.reshape(blocks, BLOCK).max(axis=1)
    floor = np.maximum.accumulate(peak)
    floor = np.repeat(floor, BLOCK)[:F] - 8.0
    out = np.maximum(logs, floor[None, :])
    return ((out + 4.0) / 4.0).astype(np.float32)


def wav_to_board_bin(wav16k, out_path):
    """record -> (128,1003) fp32 bin for the board audio rknn (fixed 10 s window)."""
    need = RATE * 10
    if len(wav16k) < need:
        wav16k = np.pad(wav16k, (0, need - len(wav16k)))
    else:
        wav16k = wav16k[:need]
    m = mel_from_wave(wav16k)  # (128, ~1000)
    if m.shape[1] < 1003:
        m = np.pad(m, ((0, 0), (0, 1003 - m.shape[1])))
    else:
        m = m[:, :1003]
    # Board RKNN audio input is (1,128,T) channel-major C-order; m is (128,T).
    # DO NOT transpose to frame-major (.T) — that corrupts the mel layout.
    m.astype(np.float32).tofile(out_path)
    return m.shape
