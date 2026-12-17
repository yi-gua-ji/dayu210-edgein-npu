"""Headless protocol test for the board TCP server."""
import socket

HOST = ("127.0.0.1", 9000)
s = socket.create_connection(HOST, timeout=120)
buf = b""
while not buf.endswith(b"\n"):
    buf += s.recv(1)
print(buf.decode())


def recv_line():
    b = b""
    while not b.endswith(b"\n"):
        d = s.recv(1)
        if not d:
            raise ConnectionError("closed")
        b += d
    return b.decode("utf-8", "replace")


def ask(prefix, q):
    s.sendall((f"{prefix} {q}\n").encode("utf-8"))
    ans, vt, at = "", None, None
    while True:
        line = recv_line()
        if line.startswith("VTIME "):
            vt = line.split()[1]
        elif line.startswith("ANS "):
            ans = line[4:]
        elif line.startswith("ATIME "):
            at = line.split()[1]
            break
    print(f"[{prefix}] vt={vt} ans={ans} at={at}")


data = open(r"D:\BME\EdgeIN\PC\rkllm-pkg\board\pixels_red_256.bin", "rb").read()
s.sendall(f"LOAD {len(data)}\n".encode())
s.sendall(data)
print("LOAD:", recv_line())

ask("ASK", "现在画面中是什么颜色？只说颜色。")
ask("FOLLOW", "画面里有没有文字？")

mel = open(r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_voice0.bin", "rb").read()
s.sendall(f"AUDIO {len(mel)}\n".encode())
s.sendall(mel)
ans, vt, at = "", None, None
while True:
    line = recv_line()
    if line.startswith("VTIME "):
        vt = line.split()[1]
    elif line.startswith("ANS "):
        ans = line[4:]
    elif line.startswith("ATIME "):
        at = line.split()[1]
        break
print(f"[AUDIO] vt={vt} ans={ans} at={at}")

s.sendall(b"BYE\n")
s.close()
print("TEST DONE")
