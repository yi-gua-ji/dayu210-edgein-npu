"""E8.12: add a voiced audio track to the full-duplex demo video.

Uses edge-tts neural Chinese voices by default; any user-recorded WAV placed in
~/edgein/audio/<key>.wav overrides the corresponding TTS line.
Run on chunge: python3 src/e812_demo_audio.py
"""
import os, asyncio, subprocess
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import av
import edge_tts
import imageio_ffmpeg

ROOT = "/home/ycg/edgein"
AUDIO_DIR = ROOT + "/audio"
os.makedirs(AUDIO_DIR, exist_ok=True)
VIDEO_IN = ROOT + "/out/edgein_duplex_demo.mp4"
VIDEO_OUT = ROOT + "/out/edgein_duplex_demo_voiced.mp4"
SR = 24000
DUR = 36.0

VOICE_USER = "zh-CN-YunxiNeural"
VOICE_MODEL = "zh-CN-XiaoxiaoNeural"

LINES = [
    ("u1", 0.4,  "你好，今天天气怎么样？",                                   VOICE_USER,  "+0%"),
    ("m1", 4.4,  "你好！我这边暂时看不到实时天气，不过可以帮你查预报或安排日程。", VOICE_MODEL, "+0%"),
    ("m2", 12.0, "另外今天适合出门，我还可以帮你…",                         VOICE_MODEL, "+0%"),
    ("u2", 14.0, "等一下，换个话题",                                         VOICE_USER,  "+12%"),
    ("m3", 16.5, "好的，已停止朗读，我在听。",                               VOICE_MODEL, "+0%"),
    ("u3", 22.2, "给我讲个笑话",                                             VOICE_USER,  "+0%"),
    ("m4", 25.8, "为什么程序员总穿格子衬衫？因为他们喜欢在代码里找 bug，也喜欢被 bug 找。", VOICE_MODEL, "+0%"),
]

def mp3_to_mono(mp3_path):
    # decode via PyAV (no ffmpeg CLI needed)
    with av.open(mp3_path) as c:
        chunks = []
        for frame in c.decode(audio=0):
            arr = frame.to_ndarray().astype(np.float32)
            if arr.ndim > 1: arr = arr.mean(axis=0)
            chunks.append(arr)
        sr = c.streams.audio[0].rate
    x = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    if sr != SR:
        from math import gcd
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x

async def synth_all():
    for key, start, text, voice, rate in LINES:
        wav = f"{AUDIO_DIR}/{key}.wav"
        if os.path.exists(wav):
            print(f"E812 USING RECORDING {wav}", flush=True)
            continue
        mp3 = f"{AUDIO_DIR}/{key}.mp3"
        for attempt in range(3):
            try:
                await edge_tts.Communicate(text, voice, rate=rate).save(mp3)
                x = mp3_to_mono(mp3)
                sf.write(wav, x, SR)
                print(f"E812 TTS {key} {len(x)/SR:.2f}s -> {wav}", flush=True)
                break
            except Exception as e:
                print(f"E812 TTS RETRY {key} attempt={attempt+1}: {e}", flush=True)
                await asyncio.sleep(1)

def load_clip(key):
    wav = f"{AUDIO_DIR}/{key}.wav"
    if not os.path.exists(wav):
        return np.zeros(0, np.float32)
    x, sr = sf.read(wav, dtype="float32")
    if x.ndim > 1: x = x.mean(axis=1)
    if sr != SR:
        from math import gcd
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x

def main():
    asyncio.run(synth_all())
    mix = np.zeros(int(DUR * SR), np.float32)
    for key, start, text, voice, rate in LINES:
        x = load_clip(key)
        if len(x) == 0: continue
        if key == "m2":
            x = x[:int(2.0 * SR)]  # PLAYBACK_STOP at t=14.0s cuts off TTS mid-sentence
        i0 = int(start * SR)
        i1 = min(len(mix), i0 + len(x))
        mix[i0:i1] += x[:i1 - i0]
        print(f"E812 MIX {key} at {start:.1f}s dur={len(x)/SR:.2f}s", flush=True)
    peak = float(np.abs(mix).max())
    if peak > 0.95: mix *= 0.95 / peak

    mix_wav = AUDIO_DIR + "/mix.wav"
    sf.write(mix_wav, mix, SR)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-i", VIDEO_IN, "-i", mix_wav,
           "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
           "-shortest", "-movflags", "+faststart", VIDEO_OUT]
    subprocess.run(cmd, check=True, capture_output=True)
    print("E812 VOICED VIDEO", VIDEO_OUT, f"{os.path.getsize(VIDEO_OUT)/1e6:.2f} MB", flush=True)

if __name__ == "__main__":
    main()
