"""E8.13: voice track for the visual + audio full-duplex demo video.
Reuses ./e812_demo_audio.py helpers; user recordings in ~/edgein/audio/v_<key>.wav override TTS.
Run on chunge: python3 src/e813_vision_demo_audio.py
"""
import os, asyncio, subprocess
import numpy as np
import soundfile as sf
import imageio_ffmpeg
import e812_demo_audio as A

A.VIDEO_IN = A.ROOT + "/out/edgein_duplex_vision_video.mp4"
A.VIDEO_OUT = A.ROOT + "/out/edgein_duplex_vision_demo.mp4"
A.LINES = [
    ("v_u1", 0.4,  "桌上这杯是什么？", A.VOICE_USER, "+0%"),
    ("v_m1", 4.4,  "这是一杯咖啡，旁边还有一本笔记本。", A.VOICE_MODEL, "+0%"),
    ("v_m2", 13.0, "这是一杯咖啡，旁边还有…", A.VOICE_MODEL, "+0%"),
    ("v_u2", 14.0, "等一下，换个话题，屏幕上的字是什么？", A.VOICE_USER, "+10%"),
    ("v_m3", 16.5, "屏幕上写着 EdgeIn Omni 实时视觉演示。", A.VOICE_MODEL, "+0%"),
    ("v_u3", 23.0, "给我讲个笑话", A.VOICE_USER, "+0%"),
    ("v_m4", 25.0, "为什么程序员总穿格子衬衫？因为他们喜欢在代码里找 bug，也喜欢被 bug 找。", A.VOICE_MODEL, "+0%"),
]
orig_mix = A.main

def main():
    asyncio.run(A.synth_all())
    mix = np.zeros(int(A.DUR * A.SR), np.float32)
    for key, start, text, voice, rate in A.LINES:
        x = A.load_clip(key)
        if len(x) == 0: continue
        if key == "v_m2": x = x[:int(1.0 * A.SR)]  # PLAYBACK_STOP at 14.0s
        i0 = int(start * A.SR); i1 = min(len(mix), i0 + len(x))
        mix[i0:i1] += x[:i1 - i0]
        print(f"E813 MIX {key} at {start:.1f}s dur={len(x)/A.SR:.2f}s", flush=True)
    peak = float(np.abs(mix).max())
    if peak > 0.95: mix *= 0.95 / peak
    mix_wav = A.AUDIO_DIR + "/vision_mix.wav"
    sf.write(mix_wav, mix, A.SR)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-y", "-i", A.VIDEO_IN, "-i", mix_wav,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                    "-shortest", "-movflags", "+faststart", A.VIDEO_OUT],
                   check=True, capture_output=True)
    print("E813 VOICED VIDEO", A.VIDEO_OUT, f"{os.path.getsize(A.VIDEO_OUT)/1e6:.2f} MB", flush=True)

if __name__ == "__main__": main()
