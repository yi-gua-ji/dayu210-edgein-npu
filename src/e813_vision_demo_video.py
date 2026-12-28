"""E8.13: visual + audio full-duplex demo video (simulated camera scene, real measured timings).

Visual tower latency 761.10 ms is measured on DAYU210 with vision_256.rknn;
other stage timings and PCM waveform come from E8.11/E8.12 measurements.
Run on chunge: python3 src/e813_vision_demo_video.py
"""
import os, wave
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/ycg/edgein"
FONT = ROOT + "/fonts/msyh.ttc"
OUT = ROOT + "/out/edgein_duplex_vision_video.mp4"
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
    h=42+len(out)*26+14
    rr(d,(x,y,x+w,y+h),12,PANEL2,accent,1)
    rr(d,(x,y,x+5,y+h),2,accent)
    txt(d,(x+16,y+8),role,f_role,accent)
    txt(d,(x+w-12,y+10),tstamp,f_ts,MUT,"ra")
    for i,ln in enumerate(out): txt(d,(x+16,y+36+i*26),ln,f_body,TXT)
    return y+h+12

def camera_scene(d,x,y,w,h,focus,t):
    """Programmatically drawn simulated camera/screen view with 16x16 patch grid."""
    rr(d,(x,y,x+w,y+h),10,(30,42,66),LINE)
    # desk background
    d.rectangle((x+8,y+8,x+w-8,y+h-8),fill=(44,58,78))
    d.rectangle((x+8,y+h-64,x+w-8,y+h-8),fill=(92,74,58))  # desk surface
    # monitor / screen
    sx,sy,sw,sh=x+34,y+26,240,116
    rr(d,(sx,sy,sx+sw,sy+sh),6,(20,28,44),ACC,2)
    txt(d,(sx+14,sy+18),"EdgeIn Omni",F(16,True),ACC)
    txt(d,(sx+14,sy+46),"Live Vision Demo",F(12),TXT)
    txt(d,(sx+14,sy+72),"DAYU210 · RK3588S",F(11),MUT)
    d.rectangle((sx+sw//2-16,sy+sh,sx+sw//2+16,sy+sh+14),fill=(50,62,84))
    # coffee cup
    cx,cy=x+132,y+204
    d.rectangle((cx-32,cy-18,cx+32,cy+46),fill=(238,238,244),outline=(180,190,205),width=2)
    d.ellipse((cx-32,cy-28,cx+32,cy-8),fill=(92,58,38))
    d.arc((cx+26,cy-4,cx+52,cy+30),-90,90,fill=(238,238,244),width=6)
    # steam
    for k in range(3):
        off=int(4*np.sin(t*2+k))
        d.line((cx-12+k*12,cy-34,cx-8+k*12+off,cy-52),fill=(180,200,220),width=2)
    # notebook
    rr(d,(x+236,y+168,x+340,y+244),4,(58,108,178),ACC,1)
    for k in range(5): d.line((x+248,y+184+k*10,x+328,y+184+k*10),fill=(170,205,245),width=1)
    # 16x16 patch grid overlay
    gx,gy,gw,gh=x+8,y+8,w-16,h-16
    for i in range(1,16):
        xx=gx+int(gw*i/16); d.line((xx,gy,xx,gy+gh),fill=(120,160,210),width=1)
        yy=gy+int(gh*i/16); d.line((gx,yy,gx+gw,yy),fill=(120,160,210),width=1)
    # focus box
    if focus=="cup":
        box=(cx-42,cy-38,cx+58,cy+56); label="coffee cup"
    elif focus=="screen":
        box=(sx-6,sy-6,sx+sw+6,sy+sh+20); label="screen text"
    else:
        box=(x+40,y+40,x+w-40,y+h-30); label="scene"
    col=WARN if focus!="none" else CYAN
    d.rectangle(box,outline=col,width=3)
    txt(d,(box[0],box[1]-15),label,F(11,True),col)
    txt(d,(x+16,y+h-24),"CAM 01 · 256x256 · 256 patches（仿真画面）",F(10),MUT)

def bar(d,x,y,w,h,frac,color,label,val,f):
    rr(d,(x,y,x+w,y+h),5,BG,LINE)
    fw=max(0,int((w-4)*min(1.0,max(0.0,frac))))
    if fw>2: rr(d,(x+2,y+2,x+2+fw,y+h-2),4,color)
    txt(d,(x,y-17),label,f,MUT); txt(d,(x+w,y-17),val,f,TXT,"ra")

def draw_frame(t):
    im=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(im)
    f2,f3,f4=F(16,True),F(13),F(11)
    rr(d,(0,0,W,62),0,PANEL); d.line((0,62,W,62),fill=LINE,width=1)
    txt(d,(24,10),"DAYU210 · EdgeIn-Omni-2B 视觉 + 语音全双工演示",F(21,True),TXT)
    txt(d,(24,38),"视觉画面为仿真绘制 · 视觉塔 761ms / 语音 RTF 0.939 / PCM 波形均为 DAYU210 实测",f4,MUT)
    rr(d,(W-330,14,W-20,48),16,(16,58,48),GREEN)
    txt(d,(W-175,31),"视觉 761ms  ·  语音 RTF 0.939",f3,GREEN,"mm")

    if t<13.0: scene,focus,action,probs,npu=1,"cup","answer",[0.05,0.86,0.03,0.02,0.01,0.03],(0.40,0.55,0.55)
    elif t<18.0: scene,focus,action,probs,npu=2,"screen","yield / listen",[0.06,0.74,0.06,0.03,0.02,0.09],(0.45,0.20,0.20)
    elif t<23.0: scene,focus,action,probs,npu=2,"screen","answer",[0.04,0.82,0.04,0.02,0.01,0.07],(0.40,0.55,0.55)
    else: scene,focus,action,probs,npu=3,"none","answer",[0.04,0.88,0.02,0.02,0.01,0.03],(0.45,0.70,0.70)

    # left: camera panel + dialogue
    rr(d,(20,76,690,376),14,PANEL,LINE)
    txt(d,(36,86),"视觉输入（摄像头 / 屏幕）→ 256 patch → 64 visual tokens",f2,CYAN)
    camera_scene(d,36,114,638,250,focus,t)
    rr(d,(20,388,690,602),14,PANEL,LINE)
    txt(d,(36,398),"多模态对话流",f2,ACC)
    txt(d,(674,401),"仿真台词 · 实测时序",f4,MUT,"ra")
    d.line((34,426,676,426),fill=LINE,width=1)
    y=436
    if scene==1:
        if t>=0.4: y=bubble(d,36,y,520,"真人（看着桌面提问）","桌上这杯是什么？",(t-0.4)/1.4,ACC,"t=0.4s")
        if t>=2.0: y=bubble(d,150,y,520,"板端视觉塔 · vision_256.rknn 实测 761 ms","[256,1536] → [64,2048] visual tokens，与声学状态融合",
                            (t-2.0)/1.4,CYAN,"t=2.0s")
        if t>=4.4: y=bubble(d,150,y,520,"模型回答 · 三核语音 RTF 0.939","这是一杯咖啡，旁边还有一本笔记本。",(t-4.4)/1.8,GREEN,"t=4.4s")
    elif scene==2:
        if t>=13.0: y=bubble(d,150,y,520,"模型回答（朗读中）· PLAYBACK_START","这是一杯咖啡，旁边还有…",(t-13.0)/1.0,GREEN,"t=13.0s")
        if t>=14.0: y=bubble(d,36,y,530,"真人打断并切换视觉焦点","等一下，换个话题，屏幕上的字是什么？",(t-14.0)/1.5,WARN,"t=14.0s")
        if t>=16.5: y=bubble(d,150,y,520,"板端视觉塔重编码 + 决策 answer","屏幕上写着 EdgeIn Omni 实时视觉演示。",(t-16.5)/1.8,GREEN,"t=16.5s")
    else:
        if t>=23.0: y=bubble(d,36,y,520,"真人（麦克风 → 16kHz Mel）","给我讲个笑话",(t-23.0)/1.2,ACC,"t=23.0s")
        if t>=25.0: y=bubble(d,150,y,520,"模型回答 · 三核语音 RTF 0.939","为什么程序员总穿格子衬衫？因为他们喜欢在代码里找 bug，也喜欢被 bug 找。",
                            (t-25.0)/2.8,GREEN,"t=25.0s")

    # right column
    rx,rw=706,554
    rr(d,(rx,76,rx+rw,236),14,PANEL,LINE)
    txt(d,(rx+16,88),"声学状态 & 语义决策",f2,ACC)
    labels=["silence","speaking","backchannel","noise","en","other"]
    for i,(lb,p) in enumerate(zip(labels,probs)):
        yy=126+i*18
        txt(d,(rx+16,yy-2),lb,f4,GREEN if i==1 else MUT)
        rr(d,(rx+120,yy,rx+292,yy+11),5,BG,LINE)
        fw=int(170*min(1.0,p))
        if fw>2: rr(d,(rx+122,yy+2,rx+122+fw,yy+9),4,GREEN if i==1 else ACC)
        txt(d,(rx+336,yy-2),f"{p:.2f}",f4,TXT,"ra")
    rr(d,(rx+356,122,rx+rw-16,220),10,BG,LINE)
    txt(d,(rx+368,130),"DecisionHead",f3,MUT)
    col=GREEN if action=="answer" else (WARN if "yield" in action else CYAN)
    txt(d,(rx+368,158),action,F(18,True),col)
    txt(d,(rx+368,190),"第 12 层早出决策",f4,MUT)

    rr(d,(rx,248,rx+rw,430),14,PANEL,LINE)
    txt(d,(rx+16,260),"NPU 三核分工（视觉 / 语音错峰）",f2,ACC)
    info=[("视觉塔 vision_256.rknn（独立 RKNN，P1）",0.95 if scene in(1,2) and t<18 else 0.05,CYAN,"761.10 ms / 帧（实测）"),
          ("CORE_0  Talker（prefix 缓存）",npu[0],ACC,"70.7ms 首帧 + 62ms/帧"),
          ("CORE_1/2  Codec 1 帧并行",(npu[1]+npu[2])/2,GREEN,"101ms/帧 → RTF 0.939")]
    for i,(lb,frac,c,note) in enumerate(info):
        bar(d,rx+16,296+i*42,rw-32,12,frac,c,lb,note,f4)

    rr(d,(rx,442,rx+rw,602),14,PANEL,LINE)
    txt(d,(rx+16,454),"关键实测指标",f2,ACC)
    kpis=[("视觉塔编码（vision_256.rknn）","761.10 ms（中位，CORE_0）"),
          ("声学状态更新","613 ms / 1 s 周期"),
          ("第 12 层早出决策","92.7～105.5 ms"),
          ("原生语音端到端","601.3 ms / RTF 0.939"),
          ("首帧音频延迟","161 ms（prefix 缓存后）")]
    for i,(k,v) in enumerate(kpis):
        yy=486+i*22; txt(d,(rx+16,yy),k,f4,MUT); txt(d,(rx+rw-16,yy),v,f3,TXT,"ra")

    rr(d,(20,614,W-20,704),14,PANEL,LINE)
    txt(d,(36,622),"板端原生 PCM 波形（e84_pcm.wav · 24 kHz · 15360 samples）",f4,MUT)
    speaking=(4.4<=t<11.6) or (13.0<=t<14.0) or (16.5<=t<19.7) or (25.0<=t<33.0)
    x0,x1,yc=36,W-36,670
    d.line((x0,yc,x1,yc),fill=LINE,width=1)
    if speaking:
        n=x1-x0; shift=int((t*900)%len(PCM)); seg=PCM[(np.arange(n)+shift)%len(PCM)]
        for xx,val in zip(range(x0,x1),seg):
            hh=int(abs(val)*170); d.line((xx,yc-hh,xx,yc+hh),fill=GREEN,width=1)
        txt(d,(W-36,622),"● 流式语音播放中",f4,GREEN,"ra")
    else: txt(d,(W//2,yc),"视觉 / 声学持续感知中，等待下一轮语音输出",f3,MUT,"mm")
    txt(d,(36,690),f"演示时间 {t:04.1f}s / {DUR:.0f}s",f4,MUT)
    return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)

def main():
    vw=cv2.VideoWriter(OUT,cv2.VideoWriter_fourcc(*"mp4v"),FPS,(W,H))
    assert vw.isOpened()
    for i in range(int(DUR*FPS)): vw.write(draw_frame(i/FPS))
    vw.release()
    print("E813 VIDEO",OUT,f"{os.path.getsize(OUT)/1e6:.2f} MB",flush=True)

if __name__=="__main__": main()
