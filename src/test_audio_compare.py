"""P0-E: four-way audio recognition comparison (10s/4s model x AUDIO/JOINT).

Purpose: localize whether the audio4 recognition anomaly ("中国的首都是哪里"
understood as unrelated content) comes from the 4s-window model itself or from
multimodal (JOINT) interference.

Requires the board server to be started TWICE (once per audio model):
  run A with audio.rknn  (10s window, 130 tokens)
  run B with audio4.rknn (4s  window, 52 tokens)
The script detects the loaded window from the READY line and only runs the
matching cases. PASS/FAIL is judged by hand from the answers (printed).
"""
import socket
import sys

HOST, PORT = "127.0.0.1", 9000
CASES = sys.argv[1:] if len(sys.argv) > 1 else ["audio", "joint"]
PX = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\pixels_red_512.bin"
MEL4 = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_test_4s.bin"       # 403 frames (SAPI voice)
MEL10 = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_test_10s.bin"     # 1003 frames (SAPI voice)


def request(cmd, payload=None, timeout=180):
    s = socket.create_connection((HOST, PORT), timeout=15)
    s.settimeout(timeout)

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
    ans, lines = "", []
    while True:
        line = rl()
        lines.append(line)
        if line.startswith("ANS "):
            ans = line[4:].strip()
        if line.startswith(("ATIME ", "ERR ", "OK ")):
            break
    s.close()
    return hello, ans, lines


hello, _, _ = request("CLEAR")
print("READY:", hello, flush=True)
parts = hello.split()
frames = int(parts[parts.index("AUDIO") + 1]) if "AUDIO" in parts else 0
mel = open(MEL4 if frames <= 500 else MEL10, "rb").read()
px = open(PX, "rb").read()
print(f"window={frames} frames, mel={len(mel)} bytes", flush=True)

# Case 1: AUDIO only (no image in context)
if "audio" in CASES:
    request("CLEAR")
    _, ans, lines = request(f"AUDIO {len(mel)} 我说了什么？请直接回答。", mel)
    print("\n[1] AUDIO-only:", ans, "|", next((l for l in lines if l.startswith('PERF')), ""), flush=True)

# Case 2: JOINT (image + audio together)
if "joint" in CASES:
    request(f"LOAD {len(px)}", px)
    _, ans, lines = request(f"JOINT {len(mel)} 我说了什么？屏幕是什么颜色？请分别回答。", mel)
print("\n[2] JOINT:", ans, "|", next((l for l in lines if l.startswith('PERF')), ""), flush=True)
