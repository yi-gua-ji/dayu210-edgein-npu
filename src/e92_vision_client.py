"""E9.2: TCP client for DAYU210 vision_llm_server (via hdc fport tcp:18880).

Usage:
  python src/e92_vision_client.py --load <emb.bin> --ask "这段视频里展示的是什么手机？"
  python src/e92_vision_client.py --follow "它用的是什么芯片？"
"""
import argparse, socket, time

HOST, PORT = "127.0.0.1", 18880

def recv_line(f):
    line = f.readline()
    if not line:
        raise RuntimeError("connection closed")
    return line.decode("utf-8", "replace").rstrip("\r\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", help="[256,1536] FP32 patch embeddings binary")
    ap.add_argument("--ask", help="question after LOAD")
    ap.add_argument("--follow", help="follow-up question (KV cache reused)")
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--timeout", type=float, default=180.0)
    a = ap.parse_args()

    s = socket.create_connection((HOST, PORT), timeout=a.timeout)
    f = s.makefile("rb")
    if a.clear:
        s.sendall(b"CLEAR\n")
        print("CLEAR ->", recv_line(f))
    if a.load:
        data = open(a.load, "rb").read()
        t0 = time.time()
        s.sendall(f"LOAD {len(data)}\n".encode() + data)
        print("LOAD ->", recv_line(f), f"({time.time()-t0:.2f}s)")
    if a.ask:
        t0 = time.time()
        s.sendall(("ASK " + a.ask + "\n").encode("utf-8"))
        vt = recv_line(f)
        print(vt)
        while True:
            ln = recv_line(f)
            if ln.startswith("ANS "):
                print("ANS", ln[4:])
            elif ln.startswith("ATIME "):
                print(ln, f"wall={time.time()-t0:.2f}s")
                break
            else:
                print("OTHER", ln)
    if a.follow:
        t0 = time.time()
        s.sendall(("FOLLOW " + a.follow + "\n").encode("utf-8"))
        while True:
            ln = recv_line(f)
            if ln.startswith("ANS "):
                print("ANS", ln[4:])
            elif ln.startswith("ATIME "):
                print(ln, f"wall={time.time()-t0:.2f}s")
                break
            else:
                print("OTHER", ln)
    s.sendall(b"BYE\n")
    f.close(); s.close()

if __name__ == "__main__":
    main()
