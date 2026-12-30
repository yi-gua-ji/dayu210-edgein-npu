"""E9.3: real DAYU210 NPU run replay (vision tower + RKLLM answers on iPhone Duo promo frames).

All numbers, frames and answer text come from the live board run recorded in
docs/e9-2-real-vision-loop.md. Timeline follows the real measured VTIME/PREFILL/GEN.
Voice-over is synthesized from the real answer text (see e93_real_npu_audio.py).
Run on chunge: python3 src/e93_real_npu_video.py
"""
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.environ.get("E93_ROOT", "/home/ycg/edgein")
FONT = os.environ.get("E93_FONT", ROOT + "/fonts/msyh.ttc")
OUT = os.environ.get("E93_OUT", ROOT + "/out/edgein_real_npu_iphone_duo_video.mp4")
F3 = os.environ.get("E93_F3", ROOT + "/out/e92_promo_3s.jpg")
F85 = os.environ.get("E93_F85", ROOT + "/out/e92_promo_85s.jpg")
W, H, FPS, DUR = 1280, 720, 30, 31.0

def F(sz, bold=False):
    try: return ImageFont.truetype(FONT, sz, index=1 if bold else 0)
    except Exception: return ImageFont.truetype(FONT, sz)

BG=(11,16,32); PANEL=(19,27,51); PANEL2=(26,37,67); LINE=(43,58,99)
TXT=(232,238,252); MUT=(159,176,212)
ACC=(78,168,255); GREEN=(56,211,159); WARN=(255,184,77); CYAN=(79,216,232)

def rr(d,box,r,fill,outline=None,width=1): d.rounded_rectangle(box,radius=r,fill=fill,outline=outline,width=width)
def txt(d,xy,s,f,fill=TXT,anchor=None): d.text(xy,s,font=f,fill=fill,anchor=anchor)
def wrap(d,s,f,maxw):
    lines,cur=[],""
    for ch in s:
        if d.textlength(cur+ch,font=f)>maxw and cur: lines.append(cur);cur=ch
        else: cur+=ch
    if cur: lines.append(cur)
    return lines

# Real measured timeline (seconds)
T1_VTIME = 0.624
T1_PREF = 1.334
T1_GEN = 16.463
T1_END = T1_VTIME + T1_PREF + T1_GEN          # 18.421
T2_VTIME = 0.620
T2_PREF = 1.386
T2_GEN = 8.536
T2_START = T1_END
T2_VEND = T2_START + T2_VTIME
T2_PEND = T2_VEND + T2_PREF
T2_END = T2_PEND + T2_GEN                     # 28.963

ANS1 = ("根据图片中的视觉信息，这部手机是荣耀 V50 Pro。以下是判断依据："
        "1. 标志性的“折叠屏”设计：这款手机最显著的特征是其屏幕可以像折纸一样展开，"
        "在图中它处于一种部分折叠的状态，这是其核心设计理念的直观展示。"
        "2. 后置摄像头布局：从手机背面可以看到，摄像头位于右上角，三个摄像头呈三角形排列。"
        "（完整输出 127 token，此处节选）")
ANS2 = ("画面中的手机处于闭合（折叠）状态。从图片细节来看，手机的铰链和连接处采用了深色、"
        "带有纹理的材质（可能是碳纤维或金属），与浅色的屏幕区域形成强烈对比。"
        "这种设计突出了其可折叠的特性，也暗示了手机在展开后可能呈现出的轻薄形态。")

FRAME3 = cv2.imread(F3)
FRAME85 = cv2.imread(F85)
assert FRAME3 is not None and FRAME85 is not None

def draw_frame(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    f2,f3,f4 = F(16,True),F(13),F(11)

    rr(d,(0,0,W,60),0,PANEL); d.line((0,60,W,60),fill=LINE,width=1)
    txt(d,(24,8),"DAYU210 · 真实 NPU 运行实录（iPhone Duo 官方宣传片）",F(21,True),TXT)
    txt(d,(24,36),"视觉塔 vision_256.rknn + RKLLM 1.3.1 W8A8 · 画面/耗时/回答均为板端真实输出",f4,MUT)
    rr(d,(W-310,12,W-20,46),16,(16,58,48),GREEN)
    txt(d,(W-165,29),"REAL BOARD RUN",f3,GREEN,"mm")

    if t < T2_START:
        stage, vms, pms, gms, ans, q, frame, tag = 1, T1_VTIME, T1_PREF, T1_GEN, ANS1, \
            "这段视频里展示的是什么手机？", FRAME3, "宣传片 3s · 展开/折叠态"
        t0 = 0.0
    elif t < T2_END:
        stage, vms, pms, gms, ans, q, frame, tag = 2, T2_VTIME, T2_PREF, T2_GEN, ANS2, \
            "画面中手机处于什么状态？重点描述铰链或边框材质。", FRAME85, "宣传片 85s · 铰链特写"
        t0 = T2_START
    else:
        stage, vms, pms, gms, ans, q, frame, tag = 3, 0,0,0,"","",FRAME85,""

    # left: real promo frame with 16x16 patch grid
    rr(d,(20,74,690,352),14,PANEL,LINE)
    txt(d,(36,84),"真实输入帧 → EdgeInstantProcessor → [256,1536] FP32",f2,CYAN)
    pic = Image.fromarray(cv2.cvtColor(cv2.resize(frame,(638,234)),cv2.COLOR_BGR2RGB))
    im.paste(pic,(36,114))
    d = ImageDraw.Draw(im)
    for i in range(1,16):
        xx=36+int(638*i/16); d.line((xx,114,xx,348),fill=(120,190,235,40),width=1)
    txt(d,(36,352-24),tag,F(11,True),CYAN)

    # right: real measured stage timeline
    if stage == 3: t0 = 0.0
    rx,rw=706,554
    rr(d,(rx,74,rx+rw,352),14,PANEL,LINE)
    txt(d,(rx+16,86),"板端真实阶段耗时（CLOCK_MONOTONIC 实测）",f2,ACC)
    local = t - t0
    stages = [
        ("视觉塔 vision_256.rknn", vms*1000, "VTIME", CYAN, 0, vms),
        ("RKLLM prefill（85/94 tok）", pms*1000, "PREFILL", ACC, vms, vms+pms),
        ("RKLLM generate（127/66 tok）", gms*1000, "GEN", GREEN, vms+pms, vms+pms+gms),
    ]
    for i,(lb,ms,code,col,a,b) in enumerate(stages):
        yy=126+i*62
        txt(d,(rx+16,yy),lb,f3,TXT)
        txt(d,(rx+rw-16,yy),f"{ms:.0f} ms",f3,col,"ra")
        rr(d,(rx+16,yy+26,rx+rw-16,yy+40),6,BG,LINE)
        if stage in (1,2):
            frac = min(1.0,max(0.0,(local-a)/(b-a))) if b>a else 0.0
            fw=int((rw-36)*frac)
            if fw>2: rr(d,(rx+18,yy+28,rx+18+fw,yy+38),4,col)
        txt(d,(rx+16,yy+44),code,f4,MUT)
    rr(d,(rx+16,312,rx+rw-16,340),8,PANEL2,LINE)
    txt(d,(rx+28,318),"模型：vision_256.rknn (650MB) + model.rkllm (2.8GB, W8A8)",f4,MUT)

    # bottom: real question + real answer streaming
    rr(d,(20,364,W-20,640),14,PANEL,LINE)
    txt(d,(36,374),"真实提问与板端回答",f2,ACC)
    txt(d,(W-36,377),"实测输出，非预设台词" if stage in(1,2) else "实测结束",f4,MUT,"ra")
    d.line((34,402,W-34,402),fill=LINE,width=1)
    if stage in (1,2):
        txt(d,(36,410),"Q:",f3,ACC); txt(d,(68,410),q,f3,TXT)
        gen_start = t0 + vms + pms
        frac = min(1.0,max(0.0,(t-gen_start)/gms))
        n = int(len(ans)*frac)
        lines = wrap(d,ans,F(17),W-80)
        out,rem=[],n
        for ln in lines:
            if rem<=0: break
            out.append(ln[:rem]); rem-=len(ln)
        for i,ln in enumerate(out[:5]): txt(d,(36,446+i*28),ln,F(17),TXT)
        txt(d,(36,610),f"生成进度 {frac*100:.0f}% · {int(frac*(127 if stage==1 else 66))} / {127 if stage==1 else 66} tok",f4,GREEN)
    else:
        txt(d,(36,424),"说明：画面、视觉塔 VTIME、RKLLM PERF 与回答文本均来自 2026-12-30 DAYU210 真实运行。",f3,TXT)
        txt(d,(36,462),"RKLLM 准确识别「折叠屏」与铰链材质，但型号受知识截止限制误认成旧机型；这是真实模型输出。",f3,MUT)
        txt(d,(36,500),"声音：真实回答文本朗读 + 板端 Talker→Codec 原生 PCM（1.28s，由回答 E6 隐藏态驱动，24kHz）。",f3,MUT)
        txt(d,(36,560),"真实数据：3s 帧 VTIME 624ms / prefill 1334ms(85tok) / gen 16463ms(127tok)",f4,CYAN)
        txt(d,(36,584),"         85s 帧 VTIME 620ms / prefill 1386ms(94tok) / gen 8536ms(66tok)",f4,CYAN)

    rr(d,(20,652,W-20,706),14,PANEL,LINE)
    txt(d,(36,668),f"回放时间 {t:04.1f}s / {DUR:.0f}s · 按真实阶段耗时 1:1 回放",f4,MUT)
    if stage in (1,2):
        rr(d,(W-300,662,W-36,696),10,(16,58,48),GREEN)
        txt(d,(W-168,679),"NPU 实时推理中",f3,GREEN,"mm")
    return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)

def main():
    vw=cv2.VideoWriter(OUT,cv2.VideoWriter_fourcc(*"mp4v"),FPS,(W,H))
    assert vw.isOpened()
    for i in range(int(DUR*FPS)): vw.write(draw_frame(i/FPS))
    vw.release()
    print("E93 VIDEO",OUT,f"{os.path.getsize(OUT)/1e6:.2f} MB",flush=True)

if __name__=="__main__": main()
