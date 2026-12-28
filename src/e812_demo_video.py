"""E8.12: render a simulated full-duplex dialogue demo video with real board-measured timings.

Dialogue text is a scripted simulation; all stage timings, probabilities, RTF and PCM
waveform come from DAYU210 measurements (docs/e7-4, e7-6, e8-11).
Run on chunge: python3 src/e812_demo_video.py
"""
import os, math, wave
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/ycg/edgein"
FONT = ROOT + "/fonts/msyh.ttc"
OUT = ROOT + "/out/edgein_duplex_demo.mp4"
W, H, FPS, DUR = 1280, 720, 30, 36.0

def F(sz, bold=False):
    try: return ImageFont.truetype(FONT, sz, index=1 if bold else 0)
    except Exception: return ImageFont.truetype(FONT, sz)

BG = (11, 16, 32); PANEL = (19, 27, 51); PANEL2 = (26, 37, 67); LINE = (43, 58, 99)
TXT = (232, 238, 252); MUT = (159, 176, 212)
ACC = (78, 168, 255); GREEN = (56, 211, 159); WARN = (255, 184, 77); RED = (255, 107, 122)
PURPLE = (180, 140, 255); CYAN = (79, 216, 232)

with wave.open(ROOT + "/out/e84_pcm.wav", "rb") as w:
    PCM = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0

def rr(d, box, r, fill, outline=None, width=1):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)

def txt(d, xy, s, font, fill=TXT, anchor=None):
    d.text(xy, s, font=font, fill=fill, anchor=anchor)

def wrap(d, s, font, maxw):
    lines, cur = [], ""
    for ch in s:
        t = cur + ch
        if d.textlength(t, font=font) > maxw and cur:
            lines.append(cur); cur = ch
        else: cur = t
    if cur: lines.append(cur)
    return lines

def bubble(d, x, y, w, role, text, shown, accent, tstamp):
    f_role = F(14, True); f_body = F(21); f_ts = F(12)
    lines = wrap(d, text, f_body, w - 36)
    full = "".join(lines)
    n = int(len(full) * max(0.0, min(1.0, shown)))
    vis = full[:n]
    # wrap visible substring preserving original line breaks
    out, rem = [], n
    for ln in lines:
        if rem <= 0: break
        out.append(ln[:rem]); rem -= len(ln)
    h = 46 + len(out) * 30 + 18
    rr(d, (x, y, x + w, y + h), 14, PANEL2, accent, 1)
    rr(d, (x, y, x + 5, y + h), 2, accent)
    txt(d, (x + 18, y + 10), role, f_role, accent)
    txt(d, (x + w - 14, y + 12), tstamp, f_ts, MUT, "ra")
    for i, ln in enumerate(out):
        txt(d, (x + 18, y + 40 + i * 30), ln, f_body, TXT)
    return y + h + 14

def bar(d, x, y, w, h, frac, color, label, val, f):
    rr(d, (x, y, x + w, y + h), 6, BG, LINE)
    fw = max(0, int((w - 4) * min(1.0, max(0.0, frac))))
    if fw > 2: rr(d, (x + 2, y + 2, x + 2 + fw, y + h - 2), 5, color)
    txt(d, (x, y - 19), label, f, MUT)
    txt(d, (x + w, y - 19), val, f, TXT, "ra")

def draw_frame(t):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    f1, f2, f3, f4 = F(24, True), F(17), F(14), F(12)

    # header
    rr(d, (0, 0, W, 62), 0, PANEL)
    d.line((0, 62, W, 62), fill=LINE, width=1)
    txt(d, (24, 12), "DAYU210 · EdgeIn-Omni-2B 原生语义全双工演示", F(22, True), TXT)
    txt(d, (24, 40), "对话文本为仿真脚本 · 阶段耗时 / 声学概率 / PCM 波形均来自板端实测", f4, MUT)
    rr(d, (W - 330, 14, W - 20, 48), 16, (16, 58, 48), GREEN)
    txt(d, (W - 175, 31), "RTF 0.939  ·  首帧音频 161 ms", f3, GREEN, "mm")

    # scenario state
    if t < 12.0:
        scene, action, probs, npu = 1, "answer", [0.06, 0.84, 0.03, 0.02, 0.01, 0.04], (0.25, 0.55, 0.55)
    elif t < 16.5:
        scene, action, probs, npu = 2, "yield / listen", [0.05, 0.72, 0.08, 0.03, 0.02, 0.10], (0.40, 0.20, 0.20)
    elif t < 22.0:
        scene, action, probs, npu = 2, "listen", [0.14, 0.58, 0.05, 0.04, 0.02, 0.17], (0.20, 0.05, 0.05)
    else:
        scene, action, probs, npu = 3, "answer", [0.04, 0.88, 0.02, 0.02, 0.01, 0.03], (0.45, 0.70, 0.70)

    # left dialogue panel
    rr(d, (20, 76, 764, 602), 14, PANEL, LINE)
    txt(d, (38, 88), "实时对话流", f2, ACC)
    txt(d, (744, 91), "仿真交互 · 实测时序", f4, MUT, "ra")
    d.line((36, 120, 748, 120), fill=LINE, width=1)

    y = 132
    if scene == 1:
        txt(d, (38, 130), "场景 1 · 正常问答（实时声学状态 → 早出决策 → 原生语音输出）", f4, MUT)
        y = 156
        if t >= 0.4:
            y = bubble(d, 38, y, 540, "真人（麦克风 → 16kHz Mel → TCP 9000）",
                       "你好，今天天气怎么样？", (t - 0.4) / 1.6, ACC, "t=0.4s")
        if t >= 2.4:
            y = bubble(d, 186, y, 540, "板端决策 · 声学 343ms + 前8层 270ms + DecisionHead ~100ms",
                       "[speaking → answer]  Mel 已送板端，开始 Prefill 与语音生成",
                       (t - 2.4) / 1.4, PURPLE, "t=2.4s")
        if t >= 4.4:
            y = bubble(d, 186, y, 540, "模型回答 · 三核流水 RTF 0.939",
                       "你好！我这边暂时看不到实时天气，不过可以帮你查预报或安排日程。",
                       (t - 4.4) / 2.2, GREEN, "t=4.4s")
    elif scene == 2:
        txt(d, (38, 130), "场景 2 · 播放中语义打断（PLAYBACK_START → PLAYBACK_STOP）", f4, MUT)
        y = 156
        if t >= 12.0:
            y = bubble(d, 186, y, 540, "模型回答（朗读中）· PLAYBACK_START",
                       "另外今天适合出门，我还可以帮你…", (t - 12.0) / 1.2, GREEN, "t=12.0s")
        if t >= 14.0:
            y = bubble(d, 38, y, 540, "真人打断（播放态 → PLAYBACK_STOP）",
                       "等一下，换个话题", (t - 14.0) / 1.2, WARN, "t=14.0s")
        if t >= 16.5:
            y = bubble(d, 186, y, 540, "板端决策 · yield → listen（停止朗读）",
                       "好的，已停止朗读，我在听。", (t - 16.5) / 1.4, PURPLE, "t=16.5s")
    else:
        txt(d, (38, 130), "场景 3 · 切换新话题（声学状态更新 → 决策 answer → 语音输出）", f4, MUT)
        y = 156
        if t >= 22.2:
            y = bubble(d, 38, y, 540, "真人（麦克风 → 16kHz Mel → TCP 9000）",
                       "给我讲个笑话", (t - 22.2) / 1.2, ACC, "t=22.2s")
        if t >= 24.0:
            y = bubble(d, 186, y, 540, "板端决策 · 声学 343ms + 前8层 270ms + DecisionHead ~100ms",
                       "[speaking → answer]  首帧音频 161 ms，开始流式播放",
                       (t - 24.0) / 1.2, PURPLE, "t=24.0s")
        if t >= 25.8:
            y = bubble(d, 186, y, 540, "模型回答 · 三核流水 RTF 0.939",
                       "为什么程序员总穿格子衬衫？因为他们喜欢在代码里找 bug，也喜欢被 bug 找。",
                       (t - 25.8) / 2.8, GREEN, "t=25.8s")

    # right column: acoustic + decision
    rx, rw = 780, 480
    rr(d, (rx, 76, rx + rw, 236), 14, PANEL, LINE)
    txt(d, (rx + 16, 88), "声学状态 & 语义决策（板端常驻服务）", f2, ACC)
    labels = ["silence", "speaking", "backchannel", "noise", "en", "other"]
    for i, (lb, p) in enumerate(zip(labels, probs)):
        yy = 126 + i * 18
        txt(d, (rx + 16, yy - 2), lb, f4, GREEN if i == 1 else MUT)
        rr(d, (rx + 120, yy, rx + 272, yy + 11), 5, BG, LINE)
        fw = int(150 * min(1.0, p))
        if fw > 2: rr(d, (rx + 122, yy + 2, rx + 122 + fw, yy + 9), 4, GREEN if i == 1 else ACC)
        txt(d, (rx + 312, yy - 2), f"{p:.2f}", f4, TXT, "ra")
    rr(d, (rx + 322, 122, rx + rw - 16, 220), 10, BG, LINE)
    txt(d, (rx + 334, 130), "DecisionHead", f3, MUT)
    col = GREEN if action == "answer" else (WARN if "yield" in action else CYAN)
    txt(d, (rx + 334, 158), action, F(20, True), col)
    txt(d, (rx + 334, 190), "第 12 层早出决策", f4, MUT)

    # right column: NPU cores & pipeline
    rr(d, (rx, 248, rx + rw, 430), 14, PANEL, LINE)
    txt(d, (rx + 16, 260), "NPU 三核分工（实测 8 帧 / 0.64 s）", f2, ACC)
    core_info = [
        ("CORE_0  Talker (prefix KV cache)", npu[0], ACC, "70.7ms 首帧 + 62ms/帧"),
        ("CORE_1  Codec 帧级并行 A", npu[1], GREEN, "1帧 hybrid 101ms"),
        ("CORE_2  Codec 帧级并行 B", npu[2], GREEN, "奇偶帧轮转 → 15360 samples"),
    ]
    for i, (lb, frac, col, note) in enumerate(core_info):
        yy = 296 + i * 42
        bar(d, rx + 16, yy, rw - 32, 12, frac, col, lb, note, f4)

    # right column: KPI
    rr(d, (rx, 442, rx + rw, 602), 14, PANEL, LINE)
    txt(d, (rx + 16, 454), "关键实测指标", f2, ACC)
    kpis = [
        ("声学状态更新", "613 ms / 1 s 周期"),
        ("第 12 层早出决策", "92.7～105.5 ms"),
        ("Text Prefill (M=256)", "113.9 tok/s (2.25 s)"),
        ("Talker 首帧（prefix 缓存）", "70.7 ms（省 220 ms）"),
        ("原生语音端到端", "601.3 ms / RTF 0.939"),
    ]
    for i, (k, v) in enumerate(kpis):
        yy = 486 + i * 22
        txt(d, (rx + 16, yy), k, f4, MUT)
        txt(d, (rx + rw - 16, yy), v, f3, TXT, "ra")

    # bottom waveform strip
    rr(d, (20, 614, W - 20, 704), 14, PANEL, LINE)
    txt(d, (36, 622), "板端 PCM 波形（e84_pcm.wav · 24 kHz · 8 帧 = 0.64 s 音频）", f4, MUT)
    speaking = (4.4 <= t < 11.0) or (12.0 <= t < 15.0) or (25.0 <= t < 35.0)
    x0, x1, yc = 36, W - 36, 670
    d.line((x0, yc, x1, yc), fill=LINE, width=1)
    if speaking:
        n = x1 - x0
        shift = int((t * 900) % len(PCM))
        seg = PCM[(np.arange(n) + shift) % len(PCM)]
        for xx, val in zip(range(x0, x1), seg):
            hh = int(abs(val) * 170)
            d.line((xx, yc - hh, xx, yc + hh), fill=GREEN, width=1)
        txt(d, (W - 36, 622), "● 流式播放中", f4, GREEN, "ra")
    else:
        txt(d, (W // 2, yc), "等待下一轮语音输出 · 常驻服务监听中", f3, MUT, "mm")
    txt(d, (36, 690), f"演示时间 {t:04.1f}s / {DUR:.0f}s", f4, MUT)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

def main():
    vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert vw.isOpened(), "VideoWriter open failed"
    for i in range(int(DUR * FPS)):
        vw.write(draw_frame(i / FPS))
    vw.release()
    print("E812 VIDEO", OUT, f"{os.path.getsize(OUT)/1e6:.2f} MB", f"{DUR}s {FPS}fps", flush=True)

if __name__ == "__main__":
    main()
