"""P0-C: multi-turn joint KV-context regression test.

Each turn uses a FRESH TCP connection to avoid the single-threaded server
sticking on a stale connection. The board-side KV state persists across
connections (it lives in the server process), so multi-turn semantics are
still exercised correctly.

Usage: python test_kv_regression.py
Exit code 0 = all checks passed.
"""
import socket
import sys
from pathlib import Path

HOST, PORT = "127.0.0.1", 9000
PX = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\pixels_red_512.bin"
MEL = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_voice0.bin"  # 4s window, 403 frames


def request(cmd, payload=None, timeout=180):
    print("START", cmd, flush=True)
    s = socket.create_connection((HOST, PORT), timeout=15)
    s.settimeout(timeout)
    out = []

    def rl():
        b = b""
        while not b.endswith(b"\n"):
            d = s.recv(1)
            if not d:
                raise ConnectionError("closed")
            b += d
        return b.decode("utf-8", "replace").strip()

    hello = rl()
    s.sendall(cmd.encode("utf-8") + b"\n")
    if payload:
        s.sendall(payload)
    ans = ""
    while True:
        line = rl()
        out.append(line)
        print(line, flush=True)
        if line.startswith("ERR"):
            s.close()
            raise RuntimeError(line)
        if line.startswith("ANS "):
            ans = line[4:].strip()
        if line.startswith(("ATIME ", "ERR ", "OK ")):
            break
    s.close()
    return ans, out, hello


def check(name, ans, keywords, lines, forbid=("屏幕内容如图",)):
    hit = [k for k in keywords if k in ans]
    bad = [f for f in forbid if f in ans]
    if name.startswith("T5"):
        ok = bool(hit) and not bad and "红色" not in ans
    else:
        vision = "红色" in ans
        audio = "首都" in ans or "北京" in ans
        print("visual_keyword=", vision, "audio_keyword=", audio, flush=True)
        ok = vision and audio and not bad
    perf = next((l for l in lines if l.startswith("PERF ")), "")
    results.append((name, ok, ans, perf))
    print(("PASS" if ok else "FAIL"), "|", name, "|", ans, "|", perf, flush=True)
    return ok


results = []
px = open(PX, "rb").read()
mel = open(MEL, "rb").read()

if len(mel) != 128*403*4:
    raise ValueError("audio4 expects 128 x 403 float32 values")
import numpy as np
ref = Path(MEL).with_name("mel_voice0_10s.bin")
if ref.exists():
    # mel_pc.py writes (128,T) channel-major C-order; 4s and 10s windows share
    # the same valid speech prefix (log-mel normalization may differ slightly).
    a = np.frombuffer(mel, dtype="<f4").reshape(128, 403)[:, :220]
    b = np.frombuffer(ref.read_bytes(), dtype="<f4").reshape(128, 1003)[:, :220]
    cos = float((a.reshape(-1) @ b.reshape(-1)) / (np.linalg.norm(a) * np.linalg.norm(b)))
    if cos < 0.999:
        raise ValueError(f"voice0 prefix mismatch with 10s reference: cos={cos:.6f}")
    print(f"mel prefix cosine={cos:.6f}", flush=True)

# T0: clear state
request("CLEAR")

# T1: first joint turn, image + audio prefilled
request(f"LOAD {len(px)}", px)
ans, lines, _ = request(f"JOINT {len(mel)} 屏幕是什么颜色？我说了什么？请分别回答。", mel)
check("T1 首轮图音联合", ans, ["红色", "北京"], lines)

# T2: same screen, KV reuse path (audio-only turn)
ans, lines, _ = request(f"JOINT {len(mel)} 屏幕还是什么颜色？我说了什么？请分别简短回答。", mel)
check("T2 同画面 KV 复用追问", ans, ["红色", "北京"], lines)

# T3: pure audio-only command after image is in KV
ans, lines, _ = request(f"AUDIO {len(mel)} 结合屏幕内容，我说了什么？屏幕是什么颜色？", mel)
check("T3 纯音频轮复用屏幕 KV", ans, ["红色", "北京"], lines)

# T4: force vision rebuild with same image
request(f"LOAD {len(px)}", px)
ans, lines, _ = request(f"JOINT {len(mel)} 屏幕是什么颜色？我说了什么？", mel)
check("T4 重建视觉后联合推理", ans, ["红色", "北京"], lines)

# T5: CLEAR isolation
request("CLEAR")
ans, lines, _ = request("FOLLOW 屏幕是什么颜色？如果没有图像请说不知道。")
check("T5 CLEAR 后无残留上下文", ans, ["不知道", "没有", "无法", "看不到", "未"], lines)

passed = sum(1 for _, ok, _, _ in results if ok)
print(f"\nRESULT: {passed}/{len(results)} passed", flush=True)
sys.exit(0 if passed == len(results) else 1)
