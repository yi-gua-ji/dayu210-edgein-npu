"""E9.3: voice-over for the real DAYU210 NPU replay video.
Reads the exact real answer text from e93_real_npu_video.py and mixes it at the
measured generation start times. Run on chunge: python3 src/e93_real_npu_audio.py
"""
import os, asyncio, subprocess
import numpy as np
import soundfile as sf
import imageio_ffmpeg
import edge_tts
import e812_demo_audio as A
import e93_real_npu_video as V

VIDEO_IN = V.OUT
VIDEO_OUT = V.OUT.replace("_video.mp4", ".mp4")
AUDIO_DIR = A.AUDIO_DIR
SR, DUR = A.SR, A.DUR

LINES = [
    ("e93_a1", V.T1_VTIME + V.T1_PREF,
     "根据图片中的视觉信息，这部手机是荣耀 V50 Pro。以下是判断依据："
     "标志性的折叠屏设计，屏幕可以像折纸一样展开，在图中它处于部分折叠的状态。",
     A.VOICE_MODEL, "+0%"),
    ("e93_a2", V.T2_START + V.T2_VTIME + V.T2_PREF,
     "画面中的手机处于闭合（折叠）状态。从图片细节来看，手机的铰链和连接处采用了深色、"
     "带有纹理的材质，与浅色的屏幕区域形成强烈对比，突出了其可折叠的特性。",
     A.VOICE_MODEL, "+0%"),
]

async def synth_all():
    for key, start, text, voice, rate in LINES:
        wav = f"{AUDIO_DIR}/{key}.wav"
        if os.path.exists(wav): continue
        mp3 = f"{AUDIO_DIR}/{key}.mp3"
        for attempt in range(3):
            try:
                await edge_tts.Communicate(text, voice, rate=rate).save(mp3)
                x = A.mp3_to_mono(mp3)
                sf.write(wav, x, SR)
                print(f"E93 TTS {key} {len(x)/SR:.2f}s", flush=True)
                break
            except Exception as e:
                print(f"E93 TTS RETRY {key} {attempt+1}: {e}", flush=True)
                await asyncio.sleep(1)

def main():
    asyncio.run(synth_all())
    mix = np.zeros(int(DUR * SR), np.float32)
    for key, start, text, voice, rate in LINES:
        x = A.load_clip(key)
        i0 = int(start * SR); i1 = min(len(mix), i0 + len(x))
        mix[i0:i1] += x[:i1 - i0]
        print(f"E93 MIX {key} at {start:.2f}s dur={len(x)/SR:.2f}s", flush=True)
    peak = float(np.abs(mix).max())
    if peak > 0.95: mix *= 0.95 / peak
    wav = AUDIO_DIR + "/e93_real_npu_mix.wav"
    sf.write(wav, mix, SR)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-y", "-i", VIDEO_IN, "-i", wav,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                    "-shortest", "-movflags", "+faststart", VIDEO_OUT],
                   check=True, capture_output=True)
    print("E93 VOICED VIDEO", VIDEO_OUT, f"{os.path.getsize(VIDEO_OUT)/1e6:.2f} MB", flush=True)

if __name__ == "__main__": main()
