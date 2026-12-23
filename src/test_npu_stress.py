"""P0-D: NPU deadlock stress test, isolated by execution path.

Each case runs against a fresh board server (audio4.rknn, 4s window).
Every request uses a fresh TCP connection and records per-iteration status.
A hang (>timeout) or connection refusal is recorded as a failure so the
exact iteration and path can be reproduced.

Usage:
  python test_npu_stress.py audio_loop [iterations]
  python test_npu_stress.py rebuild_loop [iterations]
  python test_npu_stress.py alternate [iterations]
  python test_npu_stress.py abort [iterations]
"""
import socket
import sys
import time

HOST, PORT = "127.0.0.1", 9000
PX = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\pixels_red_512.bin"
MEL = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_voice0.bin"  # 4s, channel-major (128,403)
REQ_TIMEOUT = 120

px = open(PX, "rb").read()
mel = open(MEL, "rb").read()


def req(cmd, payload=None, timeout=REQ_TIMEOUT, abort_after=0):
    """Send one command, return (ok, label, detail)."""
    s = None
    try:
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
            if abort_after:
                s.sendall(payload[:abort_after])
                s.close()  # close mid-payload / mid-inference
                return True, "ABORT", "closed early"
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
        if any(l.startswith("ERR ") for l in lines):
            return False, "ERR", next(l for l in lines if l.startswith("ERR "))
        return True, "OK", ans[:60]
    except Exception as e:
        if s:
            try:
                s.close()
            except Exception:
                pass
        return False, type(e).__name__, str(e)[:80]


def run(case, n):
    ok, _, hello = req("CLEAR", timeout=20)
    print(f"CASE {case} n={n} HELLO={hello}", flush=True)
    if not ok:
        print("FATAL: server not ready", flush=True)
        return 1

    fails = 0
    t0 = time.time()
    for i in range(1, n + 1):
        ti = time.time()
        if case == "audio_loop":
            # AUDIO-only repeated (no image, no CLEAR between)
            ok, tag, detail = req(f"AUDIO {len(mel)} 我说了什么？请直接回答。", mel)
        elif case == "rebuild_loop":
            # The suspicious T4 path: LOAD -> CLEAR -> LOAD -> JOINT (re-encode)
            r1 = req(f"LOAD {len(px)}", px)
            r2 = req("CLEAR")
            r3 = req(f"LOAD {len(px)}", px)
            r4 = req(f"JOINT {len(mel)} 屏幕是什么颜色？我说了什么？", mel)
            ok = r1[0] and r2[0] and r3[0] and r4[0]
            tag = "+".join(x[1] for x in (r1, r2, r3, r4))
            detail = r4[2][:60]
        elif case == "alternate":
            # RKNN vision/audio vs RKLLM high-frequency alternation
            seq = [
                ("FOLLOW 1+1=?", None),
                (f"AUDIO {len(mel)} 我说了什么？", mel),
                (f"LOAD {len(px)}", px),
                ("ASK 屏幕是什么颜色？", None),
                (f"JOINT {len(mel)} 屏幕是什么颜色？我说了什么？", mel),
                ("CLEAR", None),
            ]
            results = [req(c, p) for c, p in seq]
            ok = all(r[0] for r in results)
            tag = "+".join(r[1] for r in results)
            detail = results[-1][2][:60]
        elif case == "abort":
            # client disconnects mid-inference, then a healthy probe
            r1 = req(f"AUDIO {len(mel)} 我说了什么？", mel, abort_after=len(mel) // 2)
            r2 = req(f"AUDIO {len(mel)} 我说了什么？请直接回答。", mel, timeout=60)
            ok = r1[0] and r2[0]
            tag = r1[1] + "+" + r2[1]
            detail = r2[2][:60]
        else:
            print("unknown case", case, flush=True)
            return 2
        dt = time.time() - ti
        if not ok:
            fails += 1
        print(f"  [{i}/{n}] {dt:.1f}s ok={ok} {tag} | {detail}", flush=True)
        if not ok and case != "abort":
            print(f"STOP: failure at iteration {i}", flush=True)
            break
    print(f"DONE {case}: {n - fails}/{n} ok, {fails} fails, {time.time()-t0:.1f}s", flush=True)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    case = sys.argv[1] if len(sys.argv) > 1 else "audio_loop"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    sys.exit(run(case, n))
