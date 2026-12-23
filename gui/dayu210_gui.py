# -*- coding: utf-8 -*-
"""DAYU210 NPU 看屏问答/语音理解 PC 控制台
前置：板上已运行 vision_llm_server（端口 9000），hdc fport 已建立
用法：python dayu210_gui.py
"""
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, scrolledtext, ttk

import numpy as np
import sounddevice as sd
import win32com.client

from vision_input import Image, prepare
from PIL import ImageTk, ImageOps
import mel_pc
from screen_stream import ScreenWatcher
from vad_listener import EnergyVAD, FRAME_N, SR

HDC = r"D:\tools\hdc\toolchains\hdc.exe"
MEL_TEST = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_voice0.bin"
MEL_FB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mel_fb.npy")
mel_pc.load_filters(MEL_FB)

# ---- PC TTS (Windows SAPI, offline, Huihui zh-CN) ----
tts_q = queue.Queue()
vad_state = {"on": False, "vad": None, "stream": None, "busy": False}


def tts_loop():
    speaker = win32com.client.Dispatch("SAPI.SpVoice")
    try:
        speaker.Voice = speaker.GetVoices("Language=804").Item(0)
    except Exception:
        pass
    speaker.Rate = 1
    while True:
        item = tts_q.get()
        try:
            if isinstance(item, tuple):
                text, purge = item
                # SVSFlagsAsync=1, SVSFPurgeBeforeSpeak=2.
                # First sentence of a new answer purges; follow-up sentences queue.
                if vad_state["vad"]:
                    vad_state["vad"].set_tts_active(True)  # gate mic: no AEC yet
                speaker.Speak(text, 3 if purge else 1)
                while speaker.Status.RunningState == 2:  # SRIsSpeaking
                    time.sleep(0.1)
                if vad_state["vad"]:
                    vad_state["vad"].set_tts_active(False)
            else:
                # empty string = cancel current speech (TTS toggle off)
                speaker.Speak("", 3)
                if vad_state["vad"]:
                    vad_state["vad"].set_tts_active(False)
        except Exception:
            if vad_state["vad"]:
                vad_state["vad"].set_tts_active(False)


threading.Thread(target=tts_loop, daemon=True).start()


def speak(text, purge=True):
    if state.get("tts_on") and text:
        clean = text.replace("板端输入预览", "").strip()
        if clean:
            tts_q.put((clean, purge))


SENT_END = "。！？!?；;\n"


class StreamSpeaker:
    """Emit complete sentences to TTS as the board streams answer tokens."""

    def __init__(self):
        self.buf = ""
        self.first = True

    def feed(self, chunk):
        self.buf += chunk
        while True:
            idx = -1
            for ch in SENT_END:
                p = self.buf.find(ch)
                if p >= 0 and (idx < 0 or p < idx):
                    idx = p
            if idx < 0:
                break
            sent = self.buf[:idx + 1].strip()
            self.buf = self.buf[idx + 1:]
            if sent:
                speak(sent, purge=self.first)
                self.first = False

    def flush(self):
        sent = self.buf.strip()
        if sent:
            speak(sent, purge=self.first)
        self.buf = ""


app = tk.Tk()
app.title("DAYU210 NPU 助手 — 看屏问答 / 语音理解")
app.geometry("1080x620")

state = {"loaded":False, "asked":False, "sock": None, "lock": threading.Lock(), "tts_on": True}

preview = tk.Label(app, text="板端输入预览")
preview.pack(side=tk.RIGHT, padx=8)
log_box = scrolledtext.ScrolledText(app, height=22, width=85, font=("Consolas", 10))
log_box.pack(padx=8, pady=6)
log_box.tag_config("me", foreground="#2050a0")
log_box.tag_config("bot", foreground="#a03b20")
log_box.tag_config("sys", foreground="#507050")
log_box.tag_config("time", foreground="#888888")


def log(text, tag="sys"):
    def _t():
        log_box.insert(tk.END, text + "\n", tag)
        log_box.see(tk.END)
    app.after(0, _t)


def recv_line(sock):
    buf = b""
    while True:
        c = sock.recv(1)
        if not c:
            raise ConnectionError("board closed")
        if c == b"\n":
            return buf.decode("utf-8", "replace")
        buf += c


def recv_n(sock, n):
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("board closed")
        data += chunk
    return data


def hdc_args(*cmd):
    """hdc 多设备时必须 -t 指定 DAYU210（序列号 c4010b5457 开头）"""
    try:
        r = subprocess.run([HDC, "list", "targets"], capture_output=True, text=True, timeout=10)
        serial = next((x.strip() for x in (r.stdout or "").splitlines()
                       if x.strip().startswith("c4010b5457")), None)
    except Exception:
        serial = None
    return [HDC, "-t", serial] + list(cmd) if serial else [HDC] + list(cmd)


def board_connect():
    old = state.pop("sock", None)
    if old:
        old.close()
    state.update(loaded=False, asked=False)
    try:
        subprocess.run(hdc_args("fport", "rm", "tcp:9000", "tcp:9000"),
                       capture_output=True, timeout=10)
    except Exception:
        pass
    r = subprocess.run(hdc_args("fport", "tcp:9000", "tcp:9000"),
                       capture_output=True, text=True, timeout=10)
    log("fport: " + (r.stdout or r.stderr).strip(), "sys")
    sock = socket.create_connection(("127.0.0.1", 9000), timeout=30)
    hello = recv_line(sock)
    parts = hello.split()
    if not hello.startswith("READY") or len(parts) < 4:
        sock.close()
        raise RuntimeError("板端规格异常 " + hello)
    audio = {}
    if "AUDIO" in parts:
        i = parts.index("AUDIO")
        if len(parts) > i + 2:
            audio = {"mel_frames": int(parts[i + 1]), "atok": int(parts[i + 2])}
    state.update(sock=sock, loaded=False, asked=False,
                 npatch=int(parts[1]), ntok=int(parts[2]), side=int(parts[3]), audio=audio)
    log("板端就绪: " + hello, "sys")


def send_cmd(cmd, payload=None, expect_stream=True, speak_stream=False):
    with state["lock"]:
        sock = state.get("sock")
        if sock is None:
            raise ConnectionError("未连接板端")
        sock.sendall((cmd + "\n").encode("utf-8"))
        if payload:
            sock.sendall(payload)
        result = {"vtime": None, "answer": "", "atime": None, "perf": None}
        ss = StreamSpeaker() if speak_stream else None
        try:
            while True:
                line = recv_line(sock)
                if line.startswith(("PERF ", "VTIME2 ", "NPPROF ")):
                    if line.startswith("PERF "):
                        result["perf"] = line[5:]
                    elif line.startswith("VTIME2 "):
                        result.setdefault("vtime2", line.split()[1])
                    continue
                if result["answer"] and not line.startswith("ATIME "):
                    result["answer"] += "\n" + line
                    if ss:
                        ss.feed("\n" + line)
                    continue
                if line.startswith("ERR"):
                    raise RuntimeError(line)
                if line.startswith("VTIME "):
                    result["vtime"] = line.split()[1]
                elif line.startswith("ANS "):
                    result["answer"] = line[4:]
                    if ss:
                        ss.feed(line[4:])
                    if not expect_stream:
                        break
                elif line.startswith("ATIME "):
                    result["atime"] = line.split()[1]
                    break
                elif line.startswith("OK") or line.startswith("READY") or line.startswith("ERR"):
                    result["answer"] = line
                    break
            if ss:
                ss.flush()
                result["streamed"] = True
        except Exception:
            if ss:
                tts_q.put("")  # cancel partial speech on error
            raise
        return result


def run_async(fn):
    def worker():
        try:
            fn()
        finally:
            app.after(0, enable)
    def enable():
        for b in bar.winfo_children():
            b.config(state="normal")
    for b in bar.winfo_children():
        b.config(state="disabled")
    threading.Thread(target=worker, daemon=True).start()


def do_connect():
    def _t():
        try:
            board_connect()
        except Exception as e:
            log("连接失败: " + str(e), "bot")
    run_async(_t)


def do_load_image():
    path = filedialog.askopenfilename(title="选择图片",
        filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")])
    if not path:
        return
    upload(path)


def upload(path, box=None):
    preview.config(image="", text="加载中…")

    def _t():
        try:
            state.update(loaded=False, asked=False)
            with Image.open(path) as img:
                original = ImageOps.exif_transpose(img)
                frame, data = prepare(original.crop(box) if box else original, state["side"])
            expected = state["npatch"] * 1536 * 4
            if len(data) != expected:
                raise ValueError(f"图像数据长度错误 {len(data)} != {expected}")
            res = send_cmd(f"LOAD {len(data)}", data, expect_stream=False)
            if res["answer"] != "OK loaded":
                raise RuntimeError(res["answer"])
            state.update(loaded=True, path=path)
            def show():
                preview.image = ImageTk.PhotoImage(frame)
                preview.configure(image=preview.image, text="")
            app.after(0, show)
            log("板端已接收 " + os.path.basename(path) + "，请点击③提问", "sys")
        except Exception as e:
            app.after(0, lambda: preview.config(text="未加载图片"))
            log("加载失败: " + str(e), "bot")
    run_async(_t)


def select_area():
    path = state.get("path")
    if not path:
        log("请先加载图片")
        return
    win = tk.Toplevel(app)
    win.title("拖动框选后松开，即可重新加载局部。Esc 取消")
    try:
        with Image.open(path) as source:
            img = ImageOps.exif_transpose(source).convert("RGB")
    except Exception as exc:
        win.destroy()
        log(str(exc))
        return
    w,h = img.size
    img.thumbnail((int(app.winfo_screenwidth()*.85),int(app.winfo_screenheight()*.8)))
    canvas = tk.Canvas(win,width=img.width,height=img.height,highlightthickness=0,cursor="crosshair")
    canvas.pack()
    canvas.photo = ImageTk.PhotoImage(img)
    canvas.create_image(0,0,image=canvas.photo,anchor="nw")
    rect = canvas.create_rectangle(0,0,0,0,outline="#00bfff",width=2)
    def begin(e):
        canvas.origin = (e.x,e.y)
        canvas.coords(rect,e.x,e.y,e.x,e.y)
    def drag(e):
        x,y = canvas.origin
        canvas.coords(rect,x,y,max(0,min(img.width,e.x)),max(0,min(img.height,e.y)))
    def end(e):
        drag(e)
        x,y,u,v = canvas.coords(rect)
        if abs(x-u)<4 or abs(y-v)<4:
            return
        win.destroy()
        upload(path,(round(min(x,u)*w/img.width),round(min(y,v)*h/img.height),
                     round(max(x,u)*w/img.width),round(max(y,v)*h/img.height)))
    canvas.bind("<Button-1>",begin)
    canvas.bind("<B1-Motion>",drag)
    canvas.bind("<ButtonRelease-1>",end)
    win.bind("<Escape>",lambda e: win.destroy())
    win.grab_set()


def ask_common(prefix, q, tag):
    def _t():
        try:
            if not state["loaded"] or (prefix == "FOLLOW" and not state["asked"]):
                raise RuntimeError("请先选图并用③提问，再使用④追问")
            log("我: " + q, "me")
            res = send_cmd(prefix + " " + q, speak_stream=True)
            state["asked"] = True
            if res.get("vtime"):
                log("视觉编码 " + res["vtime"] + " ms", "time")
            if res.get("perf"):
                log("LLM: " + res["perf"], "time")
            log("板: " + res["answer"], "bot")
            log("回答耗时 " + (res.get("atime") or "?") + " ms", "time")
            if not res.get("streamed"):
                speak(res["answer"])
        except Exception as e:
            log("出错: " + str(e), "bot")
    run_async(_t)


def do_ask():
    q = entry.get().strip() or "现在画面中是什么？请简要描述。"
    ask_common("ASK", q, "me")


def do_follow():
    q = entry.get().strip() or "画面里有什么？"
    ask_common("FOLLOW", q, "me")


def do_audio():
    def _t():
        try:
            state.update(loaded=False, asked=False)
            data = open(MEL_TEST, "rb").read()
            log("语音测试：发送 10s 语音特征（内容：中国的首都是哪里？）", "me")
            res = send_cmd(f"AUDIO {len(data)}", data, speak_stream=True)
            if res.get("vtime"):
                log("语音编码 " + res["vtime"] + " ms", "time")
            log("板: " + res["answer"], "bot")
            log("回答耗时 " + (res.get("atime") or "?") + " ms", "time")
            if not res.get("streamed"):
                speak(res["answer"])
        except Exception as e:
            log("出错: " + str(e), "bot")
    run_async(_t)


def do_clear():
    def _t():
        try:
            state.update(loaded=False, asked=False)
            res = send_cmd("CLEAR", expect_stream=False)
            log("上下文已清空", "sys")
        except Exception as e:
            log("出错: " + str(e), "bot")
    run_async(_t)


def do_tts_toggle():
    state["tts_on"] = not state["tts_on"]
    tts_btn.config(text="🔊 朗读：开" if state["tts_on"] else "🔇 朗读：关")
    if not state["tts_on"]:
        tts_q.put("")  # purge: empty text cancels current speech


# ---- 麦克风：按住说话，松开提交 ----
mic_state = {"stream": None, "frames": []}


def mic_press():
    if mic_state["stream"]:
        return
    tts_q.put("")  # interrupt current speech when user starts push-to-talk
    mic_state["frames"] = []

    def cb(indata, frames, t, status):
        mic_state["frames"].append(indata.copy())
    mic_state["stream"] = sd.InputStream(samplerate=16000, channels=1,
                                         dtype="float32", callback=cb)
    mic_state["stream"].start()
    win = state.get("audio", {}).get("mel_frames", 1003) / 100.0
    mic_btn.config(text="🎤 正在录音…松开提交", bg="#ffd0d0")
    log(f"录音中…（最长 {win:.0f} 秒）", "sys")
    state["mic_deadline"] = time.time() + win


def mic_auto_check():
    if mic_state["stream"] and time.time() > state.get("mic_deadline", 0):
        mic_release()
    else:
        app.after(500, mic_auto_check)


def submit_voice(wav, via_async=True):
    """Send a recorded utterance to the board (shared by push-to-talk and VAD)."""
    dur = len(wav) / SR
    if dur < 0.4:
        log("录音太短（%.1f 秒），已忽略" % dur, "bot")
        return
    log("录音 %.1f 秒，提取特征并发送…" % dur, "sys")

    def _t():
        try:
            state.update(loaded=False, asked=False)
            binp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mic_mel.bin")
            frames = state.get("audio", {}).get("mel_frames", 1003)
            mel_pc.wav_to_board_bin(wav, binp, target_frames=frames)
            data = open(binp, "rb").read()
            # 有画面且已预填充（或待预填充）→ 走联合推理；无画面 → 纯语音
            if state.get("loaded"):
                cmd = f"JOINT {len(data)} 请听我的语音提问，并结合屏幕内容直接回答。"
            else:
                cmd = f"AUDIO {len(data)} 请听我的语音提问，并直接回答。"
            res = send_cmd(cmd, data, speak_stream=True)
            if res.get("vtime"):
                log("语音编码 " + res["vtime"] + " ms", "time")
            if res.get("vtime2"):
                log("视觉编码 " + res["vtime2"] + " ms", "time")
            if res.get("perf"):
                log("LLM: " + res["perf"], "time")
            log("板: " + res["answer"], "bot")
            log("回答耗时 " + (res.get("atime") or "?") + " ms", "time")
            if not res.get("streamed"):
                speak(res["answer"])
        except Exception as e:
            log("出错: " + str(e), "bot")
    if via_async:
        run_async(_t)
    else:
        _t()


def mic_release():
    st = mic_state.get("stream")
    if not st:
        return
    mic_state["stream"] = None
    st.stop(); st.close()
    mic_btn.config(text="🎤 按住说话", bg=mic_btn.default_bg)
    wav = np.concatenate(mic_state["frames"])[:, 0] if mic_state["frames"] else np.zeros(0, np.float32)
    submit_voice(wav, via_async=True)


# ---- P1-2: continuous screen stream ----
# PREFILL warms visual KV (10s -> 3.2s) but increases P0-D deadlock risk;
# keep it opt-in until the RKLLM/RKNPU driver issue is resolved.
stream_state = {"on": False, "busy": False, "watcher": ScreenWatcher(), "prefill": False}


def stream_upload():
    """Load the changed screen and optionally warm up visual KV before the user speaks."""
    if stream_state["busy"] or state.get("sock") is None:
        return
    stream_state["busy"] = True
    try:
        img = stream_state["watcher"].capture_full()
        frame, data = prepare(img, state["side"])
        expected = state["npatch"] * 1536 * 4
        if len(data) != expected:
            raise ValueError(f"图像数据长度错误 {len(data)} != {expected}")
        res = send_cmd(f"LOAD {len(data)}", data, expect_stream=False)
        if res["answer"] != "OK loaded":
            raise RuntimeError(res["answer"])
        state.update(loaded=True, path="<screen>")
        pre = ""
        if stream_state["prefill"]:
            pr = send_cmd("PREFILL", expect_stream=False)
            pre = " + " + pr["answer"]
        def show():
            preview.image = ImageTk.PhotoImage(frame)
            preview.configure(image=preview.image, text="")
        app.after(0, show)
        log("屏幕流自动更新" + pre, "sys")
    except Exception as e:
        log("屏幕流出错: " + str(e), "bot")
    finally:
        stream_state["busy"] = False


def stream_loop():
    while True:
        time.sleep(1.0)
        if not stream_state["on"]:
            continue
        try:
            if stream_state["watcher"].changed(time.time()):
                stream_upload()
        except Exception as e:
            log("屏幕流采集异常: " + str(e), "bot")


def do_stream_toggle():
    stream_state["on"] = not stream_state["on"]
    stream_btn.config(text="📺 屏幕流：开" if stream_state["on"] else "📺 屏幕流：关",
                      bg="#d0f0d0" if stream_state["on"] else stream_btn.default_bg)
    if stream_state["on"]:
        stream_state["watcher"].prev = None  # baseline on current screen
        log("屏幕流已开启（画面变化自动 LOAD，不叠加 CLEAR；PREFILL 预热默认关闭以规避死锁）", "sys")
    else:
        log("屏幕流已关闭", "sys")


# ---- P1-3: hands-free VAD listening (TTS-gated, no AEC yet) ----
def vad_loop():
    q = queue.Queue()

    def cb(indata, frames, t, status):
        if vad_state["on"]:
            q.put(indata.copy())

    vad = EnergyVAD()
    vad_state["vad"] = vad
    while True:
        if not vad_state["on"]:
            time.sleep(0.2)
            continue
        vad.max_seconds = state.get("audio", {}).get("mel_frames", 1003) / 100.0
        st = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                            blocksize=FRAME_N, callback=cb)
        st.start()
        vad_state["stream"] = st
        while vad_state["on"]:
            try:
                block = q.get(timeout=0.5)
            except queue.Empty:
                continue
            utter = vad.feed(block)
            if utter is not None and not vad_state["busy"]:
                vad_state["busy"] = True
                try:
                    submit_voice(utter, via_async=False)
                finally:
                    vad_state["busy"] = False
                    vad.set_tts_active(False)
        st.stop(); st.close()
        vad_state["stream"] = None


def do_vad_toggle():
    vad_state["on"] = not vad_state["on"]
    vad_btn.config(text="🎧 免按键：开" if vad_state["on"] else "🎧 免按键：关",
                   bg="#d0f0d0" if vad_state["on"] else vad_btn.default_bg)
    if vad_state["on"]:
        log("免按键监听已开启（开口即提问；朗读期间麦克风门控防自激）", "sys")
    else:
        log("免按键监听已关闭", "sys")


bar = tk.Frame(app); bar.pack(pady=2)
tk.Button(bar, text="① 连接板端", width=12, command=do_connect).pack(side=tk.LEFT, padx=3)
tk.Button(bar, text="② 选择图片加载", width=14, command=do_load_image).pack(side=tk.LEFT, padx=3)
tk.Button(bar, text="框选局部", command=select_area).pack(side=tk.LEFT)
tk.Button(bar, text="③ 提问(带图)", width=12, command=do_ask).pack(side=tk.LEFT, padx=3)
tk.Button(bar, text="④ 追问(纯文本)", width=13, command=do_follow).pack(side=tk.LEFT, padx=3)
tk.Button(bar, text="⑤ 语音测试", width=11, command=do_audio).pack(side=tk.LEFT, padx=3)
tk.Button(bar, text="清空上下文", width=10, command=do_clear).pack(side=tk.LEFT, padx=3)
tts_btn = tk.Button(bar, text="🔊 朗读：开", width=11, command=do_tts_toggle)
tts_btn.pack(side=tk.LEFT, padx=3)
mic_btn = tk.Button(bar, text="🎤 按住说话", width=11)
mic_btn.default_bg = mic_btn.cget("bg")
mic_btn.pack(side=tk.LEFT, padx=3)
mic_btn.bind("<ButtonPress-1>", lambda e: mic_press())
mic_btn.bind("<ButtonRelease-1>", lambda e: mic_release())
app.after(500, mic_auto_check)
stream_btn = tk.Button(bar, text="📺 屏幕流：关", width=12, command=do_stream_toggle)
stream_btn.default_bg = stream_btn.cget("bg")
stream_btn.pack(side=tk.LEFT, padx=3)
vad_btn = tk.Button(bar, text="🎧 免按键：关", width=12, command=do_vad_toggle)
vad_btn.default_bg = vad_btn.cget("bg")
vad_btn.pack(side=tk.LEFT, padx=3)
threading.Thread(target=stream_loop, daemon=True).start()
threading.Thread(target=vad_loop, daemon=True).start()

entry = tk.Entry(app, font=("Microsoft YaHei", 12)); entry.pack(fill=tk.X, padx=8, pady=4)
entry.insert(0, "请简短描述图片中的主要内容。")

hint = ("流程：①连接 → ②选图（小字可框选局部） → ③提问 → 之后用④追问（0.7s）；\n"
        "换新图片后直接③会自动重建上下文；⑤用固定语音（中国的首都是哪里？）测试语音理解。")
tk.Label(app, text=hint, fg="#666", justify=tk.LEFT).pack(padx=8, anchor="w")

app.protocol("WM_DELETE_WINDOW", app.destroy)
app.mainloop()
