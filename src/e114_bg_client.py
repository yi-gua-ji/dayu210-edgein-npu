"""E11.4 background-prefill client: vision + context prefill before the user asks,
then incremental question tokens -> token-level text + board-native PCM."""
import argparse, socket, time, wave, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from transformers import AutoTokenizer

VTOK = 64


def read_line(f):
    b = f.readline()
    if not b:
        raise EOFError("connection closed")
    return b.decode("utf-8", "replace").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-dir", required=True)
    ap.add_argument("--pixels", required=True, help="[256,1536] FP32 patch embeddings binary")
    ap.add_argument("--question", default="画面中手机处于什么状态？")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--port", type=int, default=18890)
    ap.add_argument("--wav", default="e114_pcm.wav")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tok_dir, local_files_only=True, trust_remote_code=True)
    pre = tok.encode("<|im_start|>user\n<|vision_start|>", add_special_tokens=False)
    vis = [-1 - k for k in range(VTOK)]
    vis_end = tok.encode("<|vision_end|>", add_special_tokens=False)
    pre_ids = pre + vis + vis_end
    ask_ids = tok.encode(a.question + "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)

    px = np.fromfile(a.pixels, np.float32)
    assert px.size == 256 * 1536, px.size
    s = socket.create_connection(("127.0.0.1", a.port), timeout=600)
    f = s.makefile("rb")
    def cmd(c):
        s.sendall((c + "\n").encode())
        return read_line(f)

    print("RESET:", cmd("RESET"), flush=True)
    t0 = time.time()
    s.sendall(f"VISION {px.nbytes}\n".encode() + px.tobytes())
    print("VISION:", read_line(f), flush=True)
    s.sendall(("PREFILL %d %s\n" % (len(pre_ids), " ".join(map(str, pre_ids)))).encode())
    print("BACKGROUND PREFILL:", read_line(f), f"wall={time.time()-t0:.2f}s", flush=True)

    # ---- user starts speaking here ----
    t_ask = time.time()
    s.sendall(("ASK %d %d %s\n" % (len(ask_ids), a.max_new, " ".join(map(str, ask_ids)))).encode())
    pcm = []
    toks = []
    first_audio = None
    while True:
        ln = read_line(f)
        if ln.startswith("TOKEN "):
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
                first_audio = time.time() - t_ask
            print(f"  {ln3} first_audio={first_audio:.2f}s", flush=True)
        elif ln.startswith("DONE "):
            print("DONE:", ln, f"ask_wall={time.time()-t_ask:.2f}s", flush=True)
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
    print("ASK_TOKENS", len(ask_ids), "TOKENS", toks, flush=True)
    print("TEXT", tok.decode(toks, skip_special_tokens=True), flush=True)
    print("FIRST_AUDIO_FROM_ASK", first_audio, flush=True)


if __name__ == "__main__":
    main()
