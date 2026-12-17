# -*- coding: utf-8 -*-
"""DAYU210 NPU 看屏问答/语音理解 PC 控制台
前置：板上已运行 vision_llm_server（端口 9000），hdc fport 已建立
用法：python dayu210_gui.py
"""
import os
import socket
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, scrolledtext, ttk

WSL_SCRIPTS = r"C:\Users\18356\Documents\Codex\2026-12-16\new-chat-2\work"
HDC = r"D:\tools\hdc\toolchains\hdc.exe"
MEL_TEST = r"D:\BME\EdgeIN\PC\rkllm-pkg\board\mel_voice0.bin"
IMG_SIZE = "256"

app = tk.Tk()
app.title("DAYU210 NPU 助手 — 看屏问答 / 语音理解")
app.geometry("780x600")

state = {"sock": None, "lock": threading.Lock()}

log_box = scrolledtext.ScrolledText(app, height=22, width=96, font=("Consolas", 10))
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


def board_connect():
    try:
        subprocess.run([HDC, "fport", "rm", "tcp:9000", "tcp:9000"],
                       capture_output=True, timeout=10)
    except Exception:
        pass
    r = subprocess.run([HDC, "fport", "tcp:9000", "tcp:9000"],
                       capture_output=True, text=True, timeout=10)
    log("fport: " + (r.stdout or r.stderr).strip(), "sys")
    sock = socket.create_connection(("127.0.0.1", 9000), timeout=30)
    hello = recv_line(sock)
    state["sock"] = sock
    log("板端就绪: " + hello, "sys")


def send_cmd(cmd, payload=None, expect_stream=True):
    with state["lock"]:
        sock = state.get("sock")
        if sock is None:
            raise ConnectionError("未连接板端")
        sock.sendall((cmd + "\n").encode("utf-8"))
        if payload:
            sock.sendall(payload)
        result = {"vtime": None, "answer": "", "atime": None}
        while True:
            line = recv_line(sock)
            if line.startswith("VTIME "):
                result["vtime"] = line.split()[1]
            elif line.startswith("ANS "):
                result["answer"] = line[4:]
                if not expect_stream:
                    break
            elif line.startswith("ATIME "):
                result["atime"] = line.split()[1]
                break
            elif line.startswith("OK") or line.startswith("READY") or line.startswith("ERR"):
                result["answer"] = line
                break
        return result


def run_async(fn):
    threading.Thread(target=fn, daemon=True).start()


def wsl_prep(script, args):
    r = subprocess.run(
        ["wsl", "-d", "RunHe", "--", "bash", "-c",
         f"source /opt/edgein-int8/env.sh && python3 /mnt/c/Users/18356/Documents/Codex/2026-12-16/new-chat-2/work/{script} {args}"],
        capture_output=True, text=True, timeout=120)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0 or "OK " not in out:
        raise RuntimeError("预处理失败: " + out[-500:])
    for line in out.splitlines():
        if line.startswith("OK "):
            return line
    return out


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

    def _t():
        try:
            log("预处理图片(WSL)…", "sys")
            info = wsl_prep("prep_image.py", f'"{path}" "{WSL_SCRIPTS}\\frame.bin" {IMG_SIZE}')
            log(info, "sys")
            data = open(WSL_SCRIPTS + "\\frame.bin", "rb").read()
            res = send_cmd(f"LOAD {len(data)}", data, expect_stream=False)
            log(res["answer"], "sys")
            log("画面已加载，可直接【提问】", "sys")
        except Exception as e:
            log("加载失败: " + str(e), "bot")
    run_async(_t)


def ask_common(prefix, q, tag):
    def _t():
        try:
            log("我: " + q, "me")
            res = send_cmd(prefix + " " + q)
            if res.get("vtime"):
                log("视觉编码 " + res["vtime"] + " ms", "time")
            log("板: " + res["answer"], "bot")
            log("回答耗时 " + (res.get("atime") or "?") + " ms", "time")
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
            data = open(MEL_TEST, "rb").read()
            log("语音测试：发送 10s 语音特征（内容：中国的首都是哪里？）", "me")
            res = send_cmd(f"AUDIO {len(data)}", data)
            if res.get("vtime"):
                log("语音编码 " + res["vtime"] + " ms", "time")
            log("板: " + res["answer"], "bot")
            log("回答耗时 " + (res.get("atime") or "?") + " ms", "time")
        except Exception as e:
            log("出错: " + str(e), "bot")
    run_async(_t)


def do_clear():
    def _t():
        try:
            res = send_cmd("CLEAR", expect_stream=False)
            log("上下文已清空", "sys")
        except Exception as e:
            log("出错: " + str(e), "bot")
    run_async(_t)


bar = tk.Frame(app); bar.pack(pady=2)
tk.Button(bar, text="① 连接板端", width=12, command=do_connect).pack(side=tk.LEFT, padx=3)
tk.Button(bar, text="② 选择图片加载", width=14, command=do_load_image).pack(side=tk.LEFT, padx=3)
tk.Button(bar, text="③ 提问(带图)", width=12, command=do_ask).pack(side=tk.LEFT, padx=3)
tk.Button(bar, text="④ 追问(纯文本)", width=13, command=do_follow).pack(side=tk.LEFT, padx=3)
tk.Button(bar, text="⑤ 语音测试", width=11, command=do_audio).pack(side=tk.LEFT, padx=3)
tk.Button(bar, text="清空上下文", width=10, command=do_clear).pack(side=tk.LEFT, padx=3)

entry = tk.Entry(app, font=("Microsoft YaHei", 12)); entry.pack(fill=tk.X, padx=8, pady=4)
entry.insert(0, "现在画面中是什么颜色？只说颜色。")

hint = ("流程：①连接 → ②选图片（约10s预处理） → ③提问 → 之后用④追问（0.7s）；\n"
        "换新图片后直接③会自动重建上下文；⑤用固定语音（中国的首都是哪里？）测试语音理解。")
tk.Label(app, text=hint, fg="#666", justify=tk.LEFT).pack(padx=8, anchor="w")

app.protocol("WM_DELETE_WINDOW", app.destroy)
app.mainloop()
