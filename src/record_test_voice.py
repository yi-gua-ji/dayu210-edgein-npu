"""Record a real-voice test clip from the PC microphone and build both mel windows.

Usage: python record_test_voice.py
3 s countdown -> record 5 s @16 kHz mono -> save wav + mel_test_4s.bin / mel_test_10s.bin
Say: "中国的首都是哪里"
"""
import sys
import time
import wave

import numpy as np
import sounddevice as sd

sys.path.insert(0, r"D:\BME\EdgeIN\PC\gui")
import mel_pc

SR = 16000
REC_S = 5
OUT_WAV = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\voice_real.wav"

print("3 秒后开始录音，请说：中国的首都是哪里", flush=True)
for i in (3, 2, 1):
    print(i, flush=True)
    time.sleep(1)
buf = sd.rec(int(SR * REC_S), samplerate=SR, channels=1, dtype="float32")
sd.wait()
wav = buf.reshape(-1)
rms = float(np.sqrt(np.mean(wav ** 2)))
print(f"recorded {len(wav)/SR:.1f}s, RMS={rms:.4f}")
if rms < 0.005:
    print("警告：音量过低，请检查麦克风", flush=True)

with wave.open(OUT_WAV, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes())
print("wav saved:", OUT_WAV, flush=True)

mel_pc.load_filters(r"D:\BME\EdgeIN\PC\gui\mel_fb.npy")
s4 = mel_pc.wav_to_board_bin(wav, r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_test_4s.bin", target_frames=403)
s10 = mel_pc.wav_to_board_bin(wav, r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_test_10s.bin", target_frames=1003)
print("mel_test_4s:", s4, " mel_test_10s:", s10, flush=True)
