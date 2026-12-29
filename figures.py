"""Draw the four report figures from the locked results. Requires Pillow and a CJK font."""
import argparse
from functools import lru_cache
from math import ceil, floor
import os
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont
from design import (CENTER, TARGET_SEEDS, SOURCE_SEEDS, SOURCE_CODES, read, move)
from analyze import NAMES, percent, display
from loop import correct

INK="#122A3A"
SUB="#435D6A"
TEAL="#006C65"
BROWN="#AB4626"
BLUE="#2E60B3"
LIGHT="#E1E9ED"
MUTED="#F2F6F7"
WHITE="#FFFFFF"
W=1700


@lru_cache(None)
def font(n, bold=False):
    choices=[os.getenv("RSI_FONT_BOLD" if bold else "RSI_FONT"),os.getenv("RSI_FONT"),
             "msyhbd.ttc" if bold else "msyh.ttc","NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc","/System/Library/Fonts/PingFang.ttc"]
    for f in choices:
        if f:
            try:
                return ImageFont.truetype(f,n)
            except OSError:
                pass
    raise OSError("Set RSI_FONT to a TrueType font with Chinese glyphs")


class Plot:
    def __init__(self,h,num,title,subtitle):
        self.img = Image.new("RGB",(W,h),WHITE)
        self.draw = ImageDraw.Draw(self.img)
        self.draw.rectangle((64,48,74,96),fill=TEAL)
        self.text(94,70,title,44,INK,bold=True)
        self.text(W-62,70,num,25,TEAL,"rm",True)
        self.text(66,136,subtitle,28,SUB)
        self.line(64,177,W-64,177,LIGHT,2)
    def text(self,x,y,label,n=28,c=INK,a="lm",bold=False):
        ft=font(n,bold)
        bounds=self.draw.textbbox((x,y),str(label),font=ft,anchor=a)
        if bounds[0]<0 or bounds[2]>W or bounds[1]<0 or bounds[3]>self.img.height:
            raise ValueError(("Label outside image",label,bounds))
        self.draw.text((x,y),str(label),font=ft,fill=c,anchor=a)
    def line(self,x,y,x2,y2,c=LIGHT,w=2):
        self.draw.line([(x,y),(x2,y2)],fill=c,width=w)
    def dot(self,x,y,r,c):
        self.draw.ellipse((x-r,y-r,x+r,y+r),fill=c)
    def cell(self,x,y,w,h,v,limit,prec=2):
        ratio=min(1,abs(v)/limit)
        rgb=(0,107,96) if v>0 else (178,67,32)
        color=tuple(round(248-(248-k)*(.13+.87*ratio**.75)) for k in rgb) if abs(v)>1e-9 else (241,244,246)
        self.draw.rounded_rectangle((x-w/2+3,y-h/2+3,x+w/2-3,y+h/2-3),radius=7,fill=color)
        label=display(v,prec,True)
        brightness=sum(weight*((v/255+.055)/1.055)**2.4 for weight,v in zip((.2126,.7152,.0722),color))
        self.text(x,y,label,27,WHITE if brightness<.203 else INK,"mm",True)
    def save(self,path):
        self.img.save(path,format="PNG",optimize=True)


def source_matrix(root,out):
    table=read(root/"table.json")
    p=Plot(1040,"图 1","六种单参数改动，在不同任务上表现如何",
           "相对共同起点的验证准确率变化，单位为百分点。绿色代表上升，橙色代表下降。")
    names=["降低学习率","取消 Dropout","取消权重衰减","加大权重衰减","加大 Dropout","提高学习率"]
    x=[425+i*226 for i in range(6)]
    for j,c in enumerate(SOURCE_CODES[1:]):
        p.text(x[j],222,names[j],26,INK,"mm",True)
        p.text(x[j],264,move(CENTER,c).split(":")[1],23,SUB,"mm")
    def deltas(s,m):
        f=lambda c:correct(table[f"{s}/{m}/{c}"]["curve"])
        return [percent(f(c)-f(CENTER)) for c in SOURCE_CODES[1:]]
    def line(label,values,y,accent=False):
        p.text(72,y,label,27,TEAL if accent else INK,bold=accent)
        for xx,v in zip(x,values):
            p.cell(xx,y,226,55,v,3)
    for r,m in enumerate(("mlp","cnn")):
        rows=[deltas(s,m) for s in SOURCE_SEEDS]
        for i,(s,vals) in enumerate(zip(SOURCE_SEEDS,rows)):
            line(f"{m.upper()}   {s}",vals,321+55*i+292*r)
        line(f"{m.upper()}   来源均值",[mean(v) for v in zip(*rows)],541+292*r,True)
    rows=[deltas(s,"cnn") for s in TARGET_SEEDS]
    line("CNN   目标均值",[mean(v) for v in zip(*rows)],908,True)
    p.text(70,983,"最后一行来自锁定决策后补齐的目标验证表。智能体在做决定时看不到这行数据。",25,SUB)
    p.save(out/"01-source.png")


def trajectory(info,out):
    series=info["summary"]
    keys=["same","cross","cold","v3"]
    vals=[v for k in keys+["random"] for v in series[k]["curve"]]
    start=floor((min(vals)-.04)*2)/2
    end=ceil((max(vals)+.06)*2)/2
    p=Plot(1020,"图 2","智能体多早找到较好的配置",
           "每轮取截至当时的最佳验证准确率，再对 12 个目标任务求平均。四幅图共用同一纵轴范围。")
    for idx,k in enumerate(keys):
        left=idx%2*801+69
        top=211+idx//2*360
        col=[TEAL,BLUE,"#775199","#8E5B23"][idx]
        p.text(left+2,top+18,NAMES[k],31,col,bold=True)
        p.text(left+732,top+18,f"AvgBest  {display(series[k]['avg']['mean'])}%",25,INK,"rm",True)
        X=lambda j:left+116+j*145
        Y=lambda value:top+273-201*(value-start)/(end-start)
        for i in range(3):
            value=start+(end-start)*i/2
            p.text(left+91,Y(value),f"{value:g}%",22,SUB,"rm")
            p.line(X(0),Y(value),X(4)+17,Y(value))
        for j in range(5):
            p.text(X(j),top+307,f"第 {j+1} 轮",22,SUB,"mm")
        for key,color,wide in [("random","#93A5AE",5),(k,col,6)]:
            y=[Y(v) for v in series[key]["curve"]]
            for j in range(4):
                p.line(X(j),y[j],X(j+1),y[j+1],color,wide)
            for j in range(5):
                p.dot(X(j),y[j],8 if key==k else 10,color)
    p.line(70,963,118,963,"#93A5AE",6)
    p.text(136,963,"同约束随机搜索的精确期望。旧版允许前两次连续改同一参数，其余三组与随机对照约束一致。",24,SUB)
    p.save(out/"02-curves.png")


def paired_heatmap(info,out):
    p=Plot(1150,"图 3","平均值背后，哪些任务获益或退步",
           "五轮 AvgBest 的配对差，单位为百分点。正数有利于左侧方法。每行对应一次目标任务。")
    keys=["same-cold","cross-cold","same-frozen","same-random","same-v3"]
    names=["CNN 经验","MLP 经验","CNN 经验","CNN 经验","CNN 经验"]
    sub=["减空库","减空库","减冻结经验","减同约束随机","减旧版"]
    x=[354+i*282 for i in range(5)]
    p.text(73,244,"种子",29,INK,bold=True)
    for i,k in enumerate(keys):
        p.text(x[i],221,names[i],28,INK,"mm",True)
        p.text(x[i],262,sub[i],26,SUB,"mm")
    for j,s in enumerate(info["seeds"]):
        y=319+56*j
        p.text(71,y,str(s),26,SUB)
        for i,k in enumerate(keys):
            p.cell(x[i],y,282,56,info["comparisons"][k]["avg"]["by_seed"][j],1.0,3)
    p.line(68,978,W-67,978)
    p.text(71,1019,"均值",27,TEAL,bold=True)
    p.text(71,1081,"胜 / 平 / 负",24,SUB)
    for i,k in enumerate(keys):
        v=info["comparisons"][k]["avg"]
        p.text(x[i],1019,display(v["mean"],signed=True),30,TEAL if v["mean"]>=0 else BROWN,"mm",True)
        p.text(x[i],1081," / ".join(map(str,v["wtl"])),26,INK,"mm")
    p.save(out/"03-pairs.png")


def effects(info,out):
    p=Plot(950,"图 4","五轮调优后，搜索效率和留出表现如何",
           "以同约束随机的均值为零点。点在右侧代表超过随机期望，显示两者的差值，单位为百分点。")
    keys=["same","cross","cold","frozen","v3","rank_cnn","free","wide"]
    s=info["summary"]
    if s["rank_cnn"]!=s["rank_mlp"]:
        raise ValueError("The two historical rankings no longer lead to the same baseline")
    cols=["avg","holdout"]
    effects={f:[s[k][f]["mean"]-s["random"][f]["mean"] for k in keys] for f in cols}
    u=max(.1,ceil(max(abs(v) for row in effects.values() for v in row)*10)/10)
    for i,k in enumerate(keys):
        y=323+i*64
        if i%2==0:
            p.draw.rectangle((64,y-31,W-64,y+31),fill=MUTED)
        p.text(78,y,"首选＋随机" if k=="rank_cnn" else NAMES[k],27,INK,bold=i in (0,1))
    for i,f in enumerate(cols):
        mid=647+620*i
        p.text(mid,226,["五轮 AvgBest","最终留出准确率"][i],30,INK,"mm",True)
        for w in (-1,0,1):
            x=mid+w*199
            p.text(x,270,f"{w*u:+.1f}" if w else "0",23,SUB,"mm")
            p.line(x,293,x,802,"#7E98A8" if w==0 else LIGHT,3 if w==0 else 1)
        for j,d in enumerate(effects[f]):
            y=323+64*j
            x=mid+199*d/u
            color=TEAL if d>=0 else BROWN
            p.line(mid,y,x,y,color,5)
            p.dot(x,y,9,color)
            p.text(mid+332,y,display(d,signed=True),26,color,"rm",True)
    p.text(70,855,"两种来源排序都首选 211，合并为“首选＋随机”。全空间随机允许同时改变多项超参数。",24,SUB)
    p.text(70,896,"每种有经验的方法另需 28 次来源训练，图中固定的是每个目标任务的五轮预算。",24,SUB)
    p.save(out/"04-gaps.png")


def build(root,summary,out):
    out.mkdir(parents=True,exist_ok=False)
    info=read(summary)
    source_matrix(root,out)
    trajectory(info,out)
    paired_heatmap(info,out)
    effects(info,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("run"))
    p.add_argument("--summary",type=Path,default=Path("results/summary.json"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    build(a.run,a.summary,a.out)
