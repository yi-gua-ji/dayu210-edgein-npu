"""Audio-only check, writes answer to UTF-8 file."""
import socket

s = socket.create_connection(("127.0.0.1", 9000), timeout=120)


def recv_line():
    b = b""
    while not b.endswith(b"\n"):
        d = s.recv(1)
        if not d:
            raise ConnectionError("closed")
        b += d
    return b.decode("utf-8", "replace")


buf = b""
while not buf.endswith(b"\n"):
    buf += s.recv(1)
print("HELLO:", buf.decode("utf-8", "replace"))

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
s.sendall(b"BYE\n")
s.close()
with open(r"C:\Users\18356\Documents\Codex\2026-12-16\new-chat-2\work\audio_answer.txt", "w", encoding="utf-8") as f:
    f.write(f"vt={vt}ms at={at}ms\nanswer: {ans}\n")
print("written")
