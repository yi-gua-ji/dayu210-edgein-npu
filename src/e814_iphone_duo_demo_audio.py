"""E8.14: voice track for the iPhone Duo promo full-duplex demo.

Mixes edge-tts Chinese dialogue (or user recordings ~/edgein/audio/d_<key>.wav)
with the official promo audio bed at low level, ducked under dialogue.
Run on chunge: python3 src/e814_iphone_duo_demo_audio.py
"""
import os, asyncio, subprocess
from math import gcd
import numpy as np
import soundfile as sf
import av
from scipy.signal import resample_poly
import edge_tts
import imageio_ffmpeg
import e812_demo_audio as A
import e814_iphone_duo_demo_video as V

ROOT = A.ROOT
VIDEO_IN = ROOT + "/out/edgein_iphone_duo_duplex_video.mp4"
VIDEO_OUT = ROOT + "/out/edgein_iphone_duo_duplex_demo.mp4"
PROMO_AUDIO = ROOT + "/assets/iphone_duo_promo_audio.m4a"
SR, DUR = A.SR, A.DUR

LINES = [
    ("d_u1", 0.4,  "这段视频里展示的是什么手机？", A.VOICE_USER, "+0%"),
    ("d_m1", 4.4,  "这是 Apple 首款可折叠 iPhone，叫 iPhone Duo。展开是 7.6 英寸内屏，闭合还有 5.4 英寸外屏。", A.VOICE_MODEL, "+0%"),
    ("d_m2", 13.0, "它的超精密铰链由一百多个组件构成…", A.VOICE_MODEL, "+0%"),
    ("d_u2", 14.0, "等一下，画面里现在展示的是什么？", A.VOICE_USER, "+10%"),
    ("d_m3", 16.5, "是 5 级钛金属铰链的特写，展开时支撑屏幕保持平整。", A.VOICE_MODEL, "+0%"),
    ("d_u3", 23.0, "那它用的是什么芯片？", A.VOICE_USER, "+0%"),
    ("d_m4", 25.0, "搭载 A20 Pro，2 纳米制程，配 VC 均热板和双电池系统，内屏视频播放最长 31 小时。", A.VOICE_MODEL, "+0%"),
]

async def synth_all():
    for key, start, text, voice, rate in LINES:
        wav = f"{A.AUDIO_DIR}/{key}.wav"
        if os.path.exists(wav):
            print(f"E814 USING RECORDING {wav}", flush=True)
            continue
        mp3 = f"{A.AUDIO_DIR}/{key}.mp3"
        for attempt in range(3):
            try:
                await edge_tts.Communicate(text, voice, rate=rate).save(mp3)
                x = A.mp3_to_mono(mp3)
                sf.write(wav, x, SR)
                print(f"E814 TTS {key} {len(x)/SR:.2f}s -> {wav}", flush=True)
                break
            except Exception as e:
                print(f"E814 TTS RETRY {key} attempt={attempt+1}: {e}", flush=True)
                await asyncio.sleep(1)

def load_promo_audio():
    with av.open(PROMO_AUDIO) as c:
        chunks = []
        for frame in c.decode(audio=0):
            arr = frame.to_ndarray().astype(np.float32)
            if arr.ndim > 1: arr = arr.mean(axis=0)
            chunks.append(arr)
        sr = c.streams.audio[0].rate
    x = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x

def main():
    asyncio.run(synth_all())
    mix = np.zeros(int(DUR * SR), np.float32)
    voice_mask = np.zeros(len(mix), np.float32)
    dialogue = np.zeros(len(mix), np.float32)
    for key, start, text, voice, rate in LINES:
        x = A.load_clip(key)
        if len(x) == 0: continue
        if key == "d_m2": x = x[:int(1.0 * SR)]  # PLAYBACK_STOP at t=14.0s
        i0 = int(start * SR); i1 = min(len(mix), i0 + len(x))
        dialogue[i0:i1] += x[:i1 - i0]
        voice_mask[max(0, i0-2400):min(len(mix), i1+2400)] = 1.0
        print(f"E814 MIX {key} at {start:.1f}s dur={len(x)/SR:.2f}s", flush=True)

    # official promo bed, time-aligned with the same promo_time() mapping
    bed = load_promo_audio()
    idx = np.array([min(len(bed)-1, int(V.promo_time(i / SR) * SR))
                    for i in range(len(mix))], dtype=np.int64)
    bed_sync = bed[idx]
    # duck bed under dialogue to 0.07, otherwise 0.14
    from scipy.ndimage import uniform_filter1d
    smooth = uniform_filter1d(voice_mask, size=int(0.15 * SR))
    gain = 0.14 * (1.0 - smooth) + 0.07 * smooth
    mix = bed_sync * gain + dialogue * 0.95
    peak = float(np.abs(mix).max())
    if peak > 0.95: mix *= 0.95 / peak

    mix_wav = A.AUDIO_DIR + "/iphone_duo_mix.wav"
    sf.write(mix_wav, mix, SR)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-y", "-i", VIDEO_IN, "-i", mix_wav,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                    "-shortest", "-movflags", "+faststart", VIDEO_OUT],
                   check=True, capture_output=True)
    print("E814 VOICED VIDEO", VIDEO_OUT, f"{os.path.getsize(VIDEO_OUT)/1e6:.2f} MB", flush=True)

if __name__ == "__main__": main()
