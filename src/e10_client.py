"""E10 resident streaming client: sends real vision embeddings + question,
receives token-level text and board-native PCM audio in real time."""
import argparse, socket, struct, time, wave, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from transformers import AutoTokenizer

VS = 248053   # <|vision_start|>
VE = 248054   # <|vision_end|>
VPAD = 248056 # <|image_pad|>
VTOK = 64


def read_line(f):
    b = f.readline()
    if not b:
        raise EOFError("connection closed")
    return b.decode("utf-8", "replace").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixels", help="[256,1536] FP32 patch embeddings binary")
    ap.add_argument("--question", default="画面中手机处于什么状态？")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18890)
    ap.add_argument("--wav", default="e10_stream_pcm.wav")
    ap.add_argument("--tok-dir", default=None)
    ap.add_argument("--ids", default=None, help="explicit space-separated token ids (skip tokenizer)")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tok_dir, local_files_only=True, trust_remote_code=True)
    if a.ids:
        ids = [int(x) for x in a.ids.split()]
    else:
        prefix = tok.encode('<|im_start|>user\n<|vision_start|>', add_special_tokens=False)
        suffix = tok.encode('<|vision_end|>' + a.question + '<|im_end|>\n<|im_start|>assistant\n',
                            add_special_tokens=False)
        ids = prefix + [-1 - k for k in range(VTOK)] + suffix
    s = socket.create_connection((a.host, a.port), timeout=600)
    f = s.makefile("rb")

    if a.pixels:
        px = np.fromfile(a.pixels, np.float32)
        assert px.size == 256 * 1536, px.size
        s.sendall(f"VISION {px.nbytes}\n".encode() + px.tobytes())
        print("SERVER:", read_line(f), flush=True)

    s.sendall(("ASK %d %d %s\n" % (len(ids), a.max_new, " ".join(map(str, ids)))).encode())
    pcm = []
    t0 = time.time()
    first_audio = None
    toks = []
    while True:
        ln = read_line(f)
        if ln.startswith("PREFILL "):
            print("  " + ln, flush=True)
        elif ln.startswith("TOKEN "):
            _, tid, ms = ln.split()
            toks.append(int(tid))
            print(f"  TOKEN {tid} ({tok.decode([int(tid)])!r}) thinker={ms} ms", flush=True)
            ln2 = read_line(f)
            assert ln2.startswith("AUDIO "), ln2
            nb = int(ln2.split()[1])
            buf = b""
            while len(buf) < nb:
                buf += f.read(nb - len(buf))
            pcm.append(np.frombuffer(buf, np.float32).copy())
            ln3 = read_line(f)
            if first_audio is None:
                first_audio = time.time() - t0
            print(f"  {ln3}  first_audio={first_audio:.2f}s", flush=True)
        elif ln.startswith("DONE "):
            print("DONE:", ln, f"wall={time.time()-t0:.2f}s", flush=True)
            break
        else:
            print("SERVER:", ln, flush=True)
            if ln.startswith("ERR"):
                break
    s.sendall(b"BYE\n")
    s.close()
    if pcm:
        x = np.concatenate(pcm)
        with wave.open(a.wav, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
        print("PCM", len(x), "peak", float(np.abs(x).max()), "->", a.wav, flush=True)
    print("TOKENS", toks, flush=True)
    print("TEXT", tok.decode(toks, skip_special_tokens=True), flush=True)


if __name__ == "__main__":
    main()
