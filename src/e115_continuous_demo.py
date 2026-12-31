"""E11.5: continuous iPhone Duo promo playback + board-verified dialogue & audio.

The official promo plays uninterrupted full-screen with its original soundtrack;
board-verified questions/answers (captured from e114_bg_resident) appear as
subtitles and are mixed in with the board-native PCM.
Usage (on chunge): python3 src/e115_continuous_demo.py --results out/e115_results.json
JSON item format:
  {"t": 3.0, "question": "...", "answer": "...", "first_audio_ms": 5048,
   "vision_ms": 902, "prefill_ms": 25689, "pcm": "/path/to/pcm.wav"}
"""
import os, json, argparse, subprocess, asyncio, wave, zlib
from math import gcd
import numpy as np
import soundfile as sf
import av
import edge_tts
import imageio_ffmpeg
from scipy.signal import resample_poly
from scipy.ndimage import uniform_filter1d

ROOT = "/home/ycg/edgein"
PROMO = ROOT + "/assets/iphone_duo_promo.mp4"
FONT = ROOT + "/fonts/msyh.ttc"
AUDIO_DIR = ROOT + "/audio"
SR = 24000
VOICE_USER = "zh-CN-YunxiNeural"
VOICE_MODEL = "zh-CN-XiaoxiaoNeural"


def load_audio(path, sr=SR):
    with av.open(path) as c:
        if not c.streams.audio:
            return np.zeros(0, np.float32)
        chunks = []
        for frame in c.decode(audio=0):
            arr = frame.to_ndarray().astype(np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=0)
            chunks.append(arr)
        src_sr = c.streams.audio[0].rate
    x = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    if src_sr != sr:
        g = gcd(src_sr, sr)
        x = resample_poly(x, sr // g, src_sr // g).astype(np.float32)
    return x


def ass_time(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=ROOT + "/out/edgein_iphone_duo_continuous_demo.mp4")
    ap.add_argument("--promo", default=PROMO)
    a = ap.parse_args()
    items = json.load(open(a.results, encoding="utf-8"))
    os.makedirs(AUDIO_DIR, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()

    # probe duration
    r = subprocess.run([ff, "-i", a.promo], capture_output=True, text=True)
    dur = 169.0
    for ln in r.stderr.splitlines():
        if "Duration:" in ln:
            p = ln.split("Duration:")[1].split(",")[0].strip().split(":")
            dur = int(p[0]) * 3600 + int(p[1]) * 60 + float(p[2])
            break
    print(f"E115 PROMO dur={dur:.2f}s items={len(items)}", flush=True)

    async def synth():
        for i, it in enumerate(items):
            for k, text, voice in [("u", it["question"], VOICE_USER),
                                   ("m", it["answer"], VOICE_MODEL)]:
                tag = f"{i}_{k}_{zlib.crc32(text.encode('utf-8')) & 0xffff}"
                wav = f"{AUDIO_DIR}/e115_{tag}.wav"
                if os.path.exists(wav):
                    continue
                mp3 = f"{AUDIO_DIR}/e115_{tag}.mp3"
                for _ in range(3):
                    try:
                        await edge_tts.Communicate(text, voice).save(mp3)
                        sf.write(wav, load_audio(mp3), SR)
                        break
                    except Exception as e:
                        print(f"E115 TTS retry {tag}: {e}", flush=True)
                        await asyncio.sleep(1)
    asyncio.run(synth())

    mix = np.zeros(int((dur + 2) * SR), np.float32)
    speech = np.zeros_like(mix)
    voice_mask = np.zeros(len(mix), np.float32)
    bed = load_audio(a.promo)
    if len(bed) == 0:
        t = np.arange(len(mix), dtype=np.float32) / SR
        bed = (0.50 * np.sin(2 * np.pi * 130.81 * t)
               + 0.30 * np.sin(2 * np.pi * 196.00 * t)
               + 0.20 * np.sin(2 * np.pi * 261.63 * t)) * (0.65 + 0.35 * np.sin(2 * np.pi * 0.05 * t)) * 0.09
        print("E115 promo has no audio stream -> ambient bed", flush=True)
    n = min(len(bed), len(mix))
    mix[:n] = bed[:n]
    ass = ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 1280", "PlayResY: 720",
           "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
           "Style: Sub,Microsoft YaHei,30,&H00FFFFFF,&H000000FF,&H00101010,&H80000000,0,0,0,0,100,100,0,0,1,2,0,2,60,60,36,1",
           "Style: Meta,Microsoft YaHei,20,&H00A0E6FF,&H000000FF,&H00101010,&H80000000,0,0,0,0,100,100,0,0,1,1,0,2,60,60,12,1",
           "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]

    for i, it in enumerate(items):
        t0 = float(it["t"])
        tag = f"{i}_u_{zlib.crc32(it['question'].encode('utf-8')) & 0xffff}"
        tagm = f"{i}_m_{zlib.crc32(it['answer'].encode('utf-8')) & 0xffff}"
        q = load_audio(f"{AUDIO_DIR}/e115_{tag}.wav")
        ans = load_audio(f"{AUDIO_DIR}/e115_{tagm}.wav")
        fa = float(it.get("first_audio_ms", 5000)) / 1000.0
        iq = int(t0 * SR)
        ia = int((t0 + fa) * SR)

        def add(buf, i0, amp):
            i1 = min(len(speech), i0 + len(buf))
            if i1 > i0:
                speech[i0:i1] += buf[:i1 - i0] * amp
                voice_mask[max(0, i0 - 2400):min(len(mix), i1 + 2400)] = 1.0

        add(q, iq, 0.95)
        pcm_dur = 0.0
        if it.get("pcm") and os.path.exists(it["pcm"]):
            pcm = load_audio(it["pcm"])
            add(pcm, ia, 1.15)
            pcm_dur = len(pcm) / SR
            print(f"E115 BOARD PCM item={i} dur={pcm_dur:.2f}s", flush=True)
        # board-native Talker/Codec voice first, then TTS reading of the full answer
        add(ans, ia + int((pcm_dur + 0.12) * SR), 0.85)
        t_end = min(dur, t0 + max(8.0, fa + pcm_dur + len(ans) / SR + 1.0))
        ass.append(f"Dialogue: 0,{ass_time(t0)},{ass_time(t0+2.8)},Sub,,0,0,0,,真人：{it['question']}")
        ass.append(f"Dialogue: 0,{ass_time(t0+fa)},{ass_time(t_end)},Sub,,0,0,0,,板端：{it['answer']}")
        meta = (f"DAYU210 真实NPU · 视觉 {it.get('vision_ms',0):.0f} ms · "
                f"后台预填充 {it.get('prefill_ms',0)/1000:.1f} s · 首声 {fa:.2f} s")
        ass.append(f"Dialogue: 1,{ass_time(t0)},{ass_time(t_end)},Meta,,0,0,0,,{meta}")

    smooth = uniform_filter1d(voice_mask, size=int(0.15 * SR))
    gain = 1.0 - 0.80 * smooth
    mix = mix * gain + speech
    pk = float(np.abs(mix).max())
    if pk > 0.95:
        mix *= 0.95 / pk
    mix = mix[:int(dur * SR)]
    mix_wav = ROOT + "/out/e115_mix.wav"
    sf.write(mix_wav, mix, SR)

    ass_path = ROOT + "/out/e115_sub.ass"
    open(ass_path, "w", encoding="utf-8").write("\n".join(ass) + "\n")
    vf = f"subtitles='{ass_path}':fontsdir='{os.path.dirname(FONT)}'"
    subprocess.run([ff, "-y", "-i", a.promo, "-i", mix_wav,
                    "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                    a.out], check=True, capture_output=True)
    print("E115 CONTINUOUS DEMO", a.out, f"{os.path.getsize(a.out)/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
