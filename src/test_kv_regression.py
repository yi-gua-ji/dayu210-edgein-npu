"""P0-C: multi-turn joint (vision+audio) KV-context regression test.

Run against board server on localhost:9000. Checks that KV reuse preserves
semantics across turns: same-screen follow-up, audio-only follow-up,
dirty rebuild, and CLEAR isolation. Exit code 0 = all checks passed.
"""
import socket
import sys

HOST, PORT = "127.0.0.1", 9000
PX = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\pixels_red_512.bin"
MEL = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_voice0.bin"  # 4s window, 403 frames


def conn():
    return socket.create_connection((HOST, PORT), timeout=300)


def recv_line(s):
    b = b""
    while not b.endswith(b"\n"):
        d = s.recv(1)
        if not d:
            raise ConnectionError("closed")
        b += d
    return b.decode("utf-8", "replace")


def request(s, cmd, payload=None, expect_through=True):
    s.sendall(cmd.encode("utf-8") + b"\n")
    if payload:
        s.sendall(payload)
    ans, lines = "", []
    while True:
        line = recv_line(s)
        lines.append(line.strip())
        if line.startswith("ANS "):
            ans = line[4:].strip()
        if line.startswith("ATIME ") or line.startswith("ERR ") or line.startswith("OK "):
            break
    return ans, lines


results = []


def check(name, ans, keywords, lines):
    hit = [k for k in keywords if k in ans]
    ok = bool(hit)
    perf = next((l for l in lines if l.startswith("PERF ")), "")
    results.append((name, ok, ans, perf))
    print(("PASS" if ok else "FAIL"), "|", name, "|", ans, "|", perf)
    return ok


s = conn()
hello = recv_line(s)
print("HELLO:", hello.strip())

px = open(PX, "rb").read()
mel = open(MEL, "rb").read()

# T1: first joint turn, image + audio prefilled
request(s, "CLEAR")
request(s, f"LOAD {len(px)}", px)
ans, lines = request(s, f"JOINT {len(mel)} 屏幕是什么颜色？我说了什么？请分别回答。", mel)
check("T1 首轮图音联合", ans, ["红色", "北京"], lines)

# T2: same screen, KV reuse path (audio-only turn)
ans, lines = request(s, f"JOINT {len(mel)} 屏幕还是什么颜色？我说了什么？请分别简短回答。", mel)
check("T2 同画面 KV 复用追问", ans, ["红色", "北京"], lines)

# T3: pure audio-only command after image is in KV
ans, lines = request(s, f"AUDIO {len(mel)} 结合屏幕内容，我说了什么？屏幕是什么颜色？", mel)
check("T3 纯音频轮复用屏幕 KV", ans, ["红色", "北京"], lines)

# T4: force vision rebuild with same image (dirty), joint again
request(s, f"LOAD {len(px)}", px)
ans, lines = request(s, f"JOINT {len(mel)} 屏幕是什么颜色？我说了什么？", mel)
check("T4 重建视觉后联合推理", ans, ["红色", "北京"], lines)

# T5: CLEAR isolation - text ask without image must not echo stale context
request(s, "CLEAR")
ans, lines = request(s, "ASK 屏幕是什么颜色？")
check("T5 CLEAR 后无残留上下文", ans, ["不知道", "没有", "无法", "看不到", "未"], lines)

s.sendall(b"BYE\n")
s.close()
passed = sum(1 for _, ok, _, _ in results if ok)
print(f"\nRESULT: {passed}/{len(results)} passed")
sys.exit(0 if passed == len(results) else 1)
