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

HOST, PORT = "127.0.0.1", 9000
PX = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\pixels_red_512.bin"
MEL = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_voice0.bin"  # 4s window, 403 frames


def request(cmd, payload=None, timeout=180):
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
        if line.startswith("ANS "):
            ans = line[4:].strip()
        if line.startswith(("ATIME ", "ERR ", "OK ")):
            break
    s.close()
    return ans, out, hello


def check(name, ans, keywords, lines, forbid=("屏幕内容如图",)):
    hit = [k for k in keywords if k in ans]
    bad = [f for f in forbid if f in ans]
    ok = bool(hit) and not bad
    perf = next((l for l in lines if l.startswith("PERF ")), "")
    results.append((name, ok, ans, perf))
    print(("PASS" if ok else "FAIL"), "|", name, "|", ans, "|", perf, flush=True)
    return ok


results = []
px = open(PX, "rb").read()
mel = open(MEL, "rb").read()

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
ans, lines, _ = request("ASK 屏幕是什么颜色？")
check("T5 CLEAR 后无残留上下文", ans, ["不知道", "没有", "无法", "看不到", "未"], lines)

passed = sum(1 for _, ok, _, _ in results if ok)
print(f"\nRESULT: {passed}/{len(results)} passed", flush=True)
sys.exit(0 if passed == len(results) else 1)
