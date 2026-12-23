"""P1 end-to-end acceptance + latency breakdown against the board server.

Simulates the GUI flow: READY -> screen LOAD + PREFILL -> audio question
(streaming sentence emission) -> KV-reuse follow-up -> second screen change.
Records wall-clock time for every stage.
"""
import os
import socket
import sys
import time

USE_PREFILL = os.environ.get("USE_PREFILL", "0") == "1"

HOST, PORT = "127.0.0.1", 9000
PX = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\pixels_red_512.bin"
MEL = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_voice0.bin"  # 4s, channel-major
SENT_END = "。！？!?；;\n"

px = open(PX, "rb").read()
mel = open(MEL, "rb").read()


def conn():
    s = socket.create_connection((HOST, PORT), timeout=15)
    s.settimeout(180)

    def rl():
        b = b""
        while not b.endswith(b"\n"):
            d = s.recv(1)
            if not d:
                raise ConnectionError("closed")
            b += d
        return b.decode("utf-8", "replace").strip()

    return s, rl


def send_simple(cmd, payload=None):
    s, rl = conn()
    hello = rl()
    t0 = time.time()
    s.sendall(cmd.encode("utf-8") + b"\n")
    if payload:
        s.sendall(payload)
    lines = []
    while True:
        line = rl()
        lines.append(line)
        if line.startswith(("OK ", "ERR ", "ATIME ")):
            break
    s.close()
    return hello, lines, time.time() - t0


def send_stream(cmd, payload=None):
    """Stream answer lines; return first-sentence time and full answer."""
    s, rl = conn()
    rl()
    t0 = time.time()
    s.sendall(cmd.encode("utf-8") + b"\n")
    if payload:
        s.sendall(payload)
    ans, buf, first_sent_t, vtime, perf = "", "", None, None, None
    while True:
        line = rl()
        dt = time.time() - t0
        if line.startswith("VTIME "):
            vtime = int(line.split()[1])
        elif line.startswith("PERF "):
            perf = line[5:]
        elif line.startswith("ANS "):
            ans = line[4:]
            buf = ans
            if any(c in buf for c in SENT_END):
                first_sent_t = dt
        elif line.startswith("ATIME "):
            atime = int(line.split()[1])
            break
        elif line.startswith("ERR "):
            raise RuntimeError(line)
        else:
            ans += "\n" + line
            buf += "\n" + line
            if first_sent_t is None and any(c in buf for c in SENT_END):
                first_sent_t = dt
    s.close()
    return ans, first_sent_t, dt, vtime, perf


print("=== 1. READY (GUI board_connect) ===", flush=True)
hello, _, _ = send_simple("CLEAR")
print("  ", hello, flush=True)

print(f"=== 2. Screen stream: LOAD + PREFILL({USE_PREFILL}) ===", flush=True)
_, lines, dt_load = send_simple(f"LOAD {len(px)}", px)
print(f"   LOAD {len(px)/1e6:.1f}MB: {dt_load:.2f}s -> {lines[-1]}", flush=True)
if USE_PREFILL:
    _, lines, dt_pre = send_simple("PREFILL")
    print(f"   PREFILL: {dt_pre:.2f}s -> {' | '.join(lines)}", flush=True)

print("=== 3. Voice question (GUI path: JOINT = vision + audio) ===", flush=True)
ans, first_t, total_t, vtime, perf = send_stream(
    f"JOINT {len(mel)} 我说了什么？屏幕是什么颜色？请分别简短回答。", mel)
print(f"   VTIME(audio)={vtime}ms  TTFT(first sentence)={first_t:.2f}s  total={total_t:.2f}s", flush=True)
print(f"   PERF: {perf}", flush=True)
print(f"   ANS: {ans[:160]}", flush=True)

print("=== 4. KV-reuse text follow-up ===", flush=True)
ans2, first2, total2, _, perf2 = send_stream("FOLLOW 屏幕是什么颜色？")
print(f"   TTFT={first2:.2f}s  total={total2:.2f}s  PERF: {perf2}", flush=True)
print(f"   ANS: {ans2[:120]}", flush=True)

print(f"=== 5. Second screen change (LOAD + PREFILL({USE_PREFILL})) ===", flush=True)
_, lines, dt_load2 = send_simple(f"LOAD {len(px)}", px)
if USE_PREFILL:
    _, lines, dt_pre2 = send_simple("PREFILL")
    print(f"   LOAD={dt_load2:.2f}s  PREFILL={dt_pre2:.2f}s -> {' | '.join(lines)}", flush=True)
else:
    print(f"   LOAD={dt_load2:.2f}s -> {lines[-1]}", flush=True)

print("=== 6. Voice question after second screen change (JOINT) ===", flush=True)
ans3, first3, total3, vtime3, perf3 = send_stream(
    f"JOINT {len(mel)} 我说了什么？屏幕是什么颜色？请分别简短回答。", mel)
print(f"   VTIME(audio)={vtime3}ms  TTFT={first3:.2f}s  total={total3:.2f}s", flush=True)
print(f"   PERF: {perf3}", flush=True)
print(f"   ANS: {ans3[:160]}", flush=True)
