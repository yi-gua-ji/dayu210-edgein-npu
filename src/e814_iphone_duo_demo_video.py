"""E8.14: visual + audio full-duplex demo using Apple's official iPhone Duo promo film.

The background frames are taken from the official 1280x720 promo (assets/iphone_duo_promo.mp4,
downloaded from apple.com.cn); overlay HUD, stage timings and PCM waveform are the
DAYU210 measurements from E8.11/E8.13. Dialogue is entirely about the iPhone Duo film.
Run on chunge: python3 src/e814_iphone_duo_demo_video.py
"""
import os, wave
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/ycg/edgein"
FONT = ROOT + "/fonts/msyh.ttc"
PROMO = ROOT + "/assets/iphone_duo_promo.mp4"
OUT = ROOT + "/out/edgein_iphone_duo_duplex_video.mp4"
W, H, FPS, DUR = 1280, 720, 30, 36.0

def F(sz, bold=False):
    try: return ImageFont.truetype(FONT, sz, index=1 if bold else 0)
    except Exception: return ImageFont.truetype(FONT, sz)

BG=(11,16,32); PANEL=(19,27,51); PANEL2=(26,37,67); LINE=(43,58,99)
TXT=(232,238,252); MUT=(159,176,212)
ACC=(78,168,255); GREEN=(56,211,159); WARN=(255,184,77); PURPLE=(180,140,255); CYAN=(79,216,232)

with wave.open(ROOT+"/out/e84_pcm.wav","rb") as w:
    PCM=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768.0

def rr(d,box,r,fill,outline=None,width=1): d.rounded_rectangle(box,radius=r,fill=fill,outline=outline,width=width)
def txt(d,xy,s,f,fill=TXT,anchor=None): d.text(xy,s,font=f,fill=fill,anchor=anchor)
def wrap(d,s,f,maxw):
    lines,cur=[],""
    for ch in s:
        if d.textlength(cur+ch,font=f)>maxw and cur: lines.append(cur);cur=ch
        else: cur+=ch
    if cur: lines.append(cur)
    return lines

def bubble(d,x,y,w,role,text,shown,accent,tstamp):
    f_role=F(13,True); f_body=F(18); f_ts=F(11)
    lines=wrap(d,text,f_body,w-32)
    full="".join(lines); n=int(len(full)*max(0.0,min(1.0,shown)))
    out,rem=[],n
    for ln in lines:
        if rem<=0: break
        out.append(ln[:rem]); rem-=len(ln)
    h=40+len(out)*26+12
    rr(d,(x,y,x+w,y+h),12,PANEL2,accent,1)
    rr(d,(x,y,x+5,y+h),2,accent)
    txt(d,(x+16,y+7),role,f_role,accent)
    txt(d,(x+w-12,y+9),tstamp,f_ts,MUT,"ra")
    for i,ln in enumerate(out): txt(d,(x+16,y+33+i*26),ln,f_body,TXT)
    return y+h+10

def promo_time(t):
    """Map demo time to promo film time (aligned with the three dialogue scenes)."""
    if t < 14.0: return t
    if t < 23.0: return 80.0 + (t - 14.0)
    return 94.0 + (t - 23.0)

def focus_box(t):
    if t < 14.0:  return (410, 55, 870, 665), "整机 / 折叠内屏", CYAN
    if t < 23.0:  return (180, 70, 1100, 650), "5 级钛金属铰链", WARN
    return (280, 60, 1000, 660), "A20 Pro 大屏性能", CYAN

def bar(d,x,y,w,h,frac,color,label,val,f):
    rr(d,(x,y,x+w,y+h),5,BG,LINE)
    fw=max(0,int((w-4)*min(1.0,max(0.0,frac))))
    if fw>2: rr(d,(x+2,y+2,x+2+fw,y+h-2),4,color)
    txt(d,(x,y-17),label,f,MUT); txt(d,(x+w,y-17),val,f,TXT,"ra")

def draw_frame(t, vcap):
    pt = promo_time(t)
    vcap.set(cv2.CAP_PROP_POS_MSEC, pt * 1000)
    ok, bgr = vcap.read()
    if not ok:
        bgr = np.zeros((H, W, 3), np.uint8)
    base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0,0,0,0))
    d = ImageDraw.Draw(ov)
    f2,f3,f4=F(16,True),F(13),F(11)

    # dark scrim for HUD legibility
    d.rectangle((0,0,W,62),fill=(11,16,32,215))
    d.rectangle((706,76,1260,602),fill=(11,16,32,198))
    d.rectangle((20,376,690,602),fill=(11,16,32,205))
    d.rectangle((20,614,W-20,704),fill=(11,16,32,215))

    # 16x16 patch grid + visual focus box (subtle, over the promo frame)
    gx,gy,gw,gh=20,72,1240,532
    for i in range(1,16):
        xx=gx+int(gw*i/16); d.line((xx,gy,xx,gy+gh),fill=(120,190,235,28),width=1)
        yy=gy+int(gh*i/16); d.line((gx,yy,gx+gw,yy),fill=(120,190,235,28),width=1)
    box,blabel,bcol=focus_box(t)
    d.rectangle(box,outline=bcol+(220,),width=3)
    d.rounded_rectangle((box[0],box[1]-24,box[0]+228,box[1]-3),4,fill=(11,16,32,205))
    txt(d,(box[0]+8,box[1]-22),f"VISUAL FOCUS · {blabel}",F(11,True),bcol)

    d.line((0,62,W,62),fill=LINE+(255,),width=1)
    txt(d,(24,10),"DAYU210 · EdgeIn-Omni-2B 视觉 + 语音全双工演示",F(21,True),TXT+(255,))
    txt(d,(24,38),"画面：Apple iPhone Duo 官方宣传片 · 视觉塔 761ms / 语音 RTF 0.939 / PCM 波形均为 DAYU210 实测",f4,MUT+(255,))
    rr(d,(W-330,14,W-20,48),16,(16,58,48,235))
    txt(d,(W-175,31),"视觉 761ms  ·  语音 RTF 0.939",f3,GREEN+(255,),"mm")

    if t<13.0: scene,focus,action,probs,npu=1,"duo","answer",[0.05,0.86,0.03,0.02,0.01,0.03],(0.40,0.55,0.55)
    elif t<18.0: scene,focus,action,probs,npu=2,"hinge","yield / listen",[0.06,0.74,0.06,0.03,0.02,0.09],(0.45,0.20,0.20)
    elif t<23.0: scene,focus,action,probs,npu=2,"hinge","answer",[0.04,0.82,0.04,0.02,0.01,0.07],(0.40,0.55,0.55)
    else: scene,focus,action,probs,npu=3,"chip","answer",[0.04,0.88,0.02,0.02,0.01,0.03],(0.45,0.70,0.70)

    # left-bottom: dialogue stream
    rr(d,(20,376,690,602),14,PANEL+(120,),LINE+(255,))
    txt(d,(36,386),"多模态对话流 · 围绕 iPhone Duo 宣传片",f2,ACC+(255,))
    txt(d,(674,389),f"宣传片 {pt:05.1f}s",f4,MUT+(255,),"ra")
    d.line((34,412,676,412),fill=LINE+(255,),width=1)
    y=422
    if scene==1:
        if t>=0.4: y=bubble(d,36,y,520,"真人（看着宣传片提问）","这段视频里展示的是什么手机？",(t-0.4)/1.4,ACC+(255,),"t=0.4s")
        if t>=2.0: y=bubble(d,150,y,520,"板端视觉塔 · vision_256.rknn 实测 761 ms","[256,1536] → [64,2048] visual tokens，与声学状态融合",
                            (t-2.0)/1.4,CYAN+(255,),"t=2.0s")
        if t>=4.4: y=bubble(d,150,y,520,"模型回答 · 三核语音 RTF 0.939","这是 Apple 首款可折叠 iPhone，叫 iPhone Duo。展开是 7.6 英寸内屏，闭合还有 5.4 英寸外屏。",
                            (t-4.4)/2.4,GREEN+(255,),"t=4.4s")
    elif scene==2:
        if t>=13.0: y=bubble(d,150,y,520,"模型回答（朗读中）· PLAYBACK_START","它的超精密铰链由一百多个组件构成…",(t-13.0)/1.0,GREEN+(255,),"t=13.0s")
        if t>=14.0: y=bubble(d,36,y,530,"真人打断并切换视觉焦点","等一下，画面里现在展示的是什么？",(t-14.0)/1.5,WARN+(255,),"t=14.0s")
        if t>=16.5: y=bubble(d,150,y,520,"板端视觉塔重编码 + 决策 answer","是 5 级钛金属铰链的特写，展开时支撑屏幕保持平整。",(t-16.5)/2.0,GREEN+(255,),"t=16.5s")
    else:
        if t>=23.0: y=bubble(d,36,y,520,"真人（麦克风 → 16kHz Mel）","那它用的是什么芯片？",(t-23.0)/1.2,ACC+(255,),"t=23.0s")
        if t>=25.0: y=bubble(d,150,y,520,"模型回答 · 三核语音 RTF 0.939","搭载 A20 Pro，2 纳米制程，配 VC 均热板和双电池系统，内屏视频播放最长 31 小时。",
                            (t-25.0)/3.0,GREEN+(255,),"t=25.0s")

    # right column
    rx,rw=706,554
    rr(d,(rx,76,rx+rw,236),14,PANEL+(120,),LINE+(255,))
    txt(d,(rx+16,88),"声学状态 & 语义决策",f2,ACC+(255,))
    labels=["silence","speaking","backchannel","noise","en","other"]
    for i,(lb,p) in enumerate(zip(labels,probs)):
        yy=126+i*18
        txt(d,(rx+16,yy-2),lb,f4,(GREEN if i==1 else MUT)+(255,))
        rr(d,(rx+120,yy,rx+292,yy+11),5,BG+(255,),LINE+(255,))
        fw=int(170*min(1.0,p))
        if fw>2: rr(d,(rx+122,yy+2,rx+122+fw,yy+9),4,(GREEN if i==1 else ACC)+(255,))
        txt(d,(rx+336,yy-2),f"{p:.2f}",f4,TXT+(255,),"ra")
    rr(d,(rx+356,122,rx+rw-16,220),10,BG+(220,),LINE+(255,))
    txt(d,(rx+368,130),"DecisionHead",f3,MUT+(255,))
    col=GREEN if action=="answer" else (WARN if "yield" in action else CYAN)
    txt(d,(rx+368,158),action,F(18,True),col+(255,))
    txt(d,(rx+368,190),"第 12 层早出决策",f4,MUT+(255,))

    rr(d,(rx,248,rx+rw,430),14,PANEL+(120,),LINE+(255,))
    txt(d,(rx+16,260),"NPU 三核分工（视觉 / 语音错峰）",f2,ACC+(255,))
    info=[("视觉塔 vision_256.rknn（独立 RKNN，P1）",0.95 if scene in(1,2) and t<18 else 0.05,CYAN,"761.10 ms / 帧（实测）"),
          ("CORE_0  Talker（prefix 缓存）",npu[0],ACC,"70.7ms 首帧 + 62ms/帧"),
          ("CORE_1/2  Codec 1 帧并行",(npu[1]+npu[2])/2,GREEN,"101ms/帧 → RTF 0.939")]
    for i,(lb,frac,c,note) in enumerate(info):
        bar(d,rx+16,296+i*42,rw-32,12,frac,c+(255,),lb,note,f4)

    rr(d,(rx,442,rx+rw,602),14,PANEL+(120,),LINE+(255,))
    txt(d,(rx+16,454),"关键实测指标",f2,ACC+(255,))
    kpis=[("视觉塔编码（vision_256.rknn）","761.10 ms（中位，CORE_0）"),
          ("声学状态更新","613 ms / 1 s 周期"),
          ("第 12 层早出决策","92.7～105.5 ms"),
          ("原生语音端到端","601.3 ms / RTF 0.939"),
          ("首帧音频延迟","161 ms（prefix 缓存后）")]
    for i,(k,v) in enumerate(kpis):
        yy=486+i*22; txt(d,(rx+16,yy),k,f4,MUT+(255,)); txt(d,(rx+rw-16,yy),v,f3,TXT+(255,),"ra")

    rr(d,(20,614,W-20,704),14,PANEL+(120,),LINE+(255,))
    txt(d,(36,622),"板端原生 PCM 波形（e84_pcm.wav · 24 kHz · 15360 samples）",f4,MUT+(255,))
    speaking=(4.4<=t<10.5) or (13.0<=t<14.0) or (16.5<=t<20.0) or (25.0<=t<34.0)
    x0,x1,yc=36,W-36,670
    d.line((x0,yc,x1,yc),fill=LINE+(255,),width=1)
    if speaking:
        n=x1-x0; shift=int((t*900)%len(PCM)); seg=PCM[(np.arange(n)+shift)%len(PCM)]
        for xx,val in zip(range(x0,x1),seg):
            hh=int(abs(val)*170); d.line((xx,yc-hh,xx,yc+hh),fill=GREEN+(255,),width=1)
        txt(d,(W-36,622),"● 流式语音播放中",f4,GREEN+(255,),"ra")
    else: txt(d,(W//2,yc),"视觉 / 声学持续感知中，等待下一轮语音输出",f3,MUT+(255,),"mm")
    txt(d,(36,690),f"演示时间 {t:04.1f}s / {DUR:.0f}s",f4,MUT+(255,))

    out = Image.alpha_composite(base, ov).convert("RGB")
    return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)

def main():
    vcap = cv2.VideoCapture(PROMO)
    assert vcap.isOpened(), PROMO
    vw=cv2.VideoWriter(OUT,cv2.VideoWriter_fourcc(*"mp4v"),FPS,(W,H))
    assert vw.isOpened()
    for i in range(int(DUR*FPS)): vw.write(draw_frame(i/FPS, vcap))
    vw.release(); vcap.release()
    print("E814 VIDEO",OUT,f"{os.path.getsize(OUT)/1e6:.2f} MB",flush=True)

if __name__=="__main__": main()
