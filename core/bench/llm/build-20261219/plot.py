"""Regenerate the two figures from verified CSV tables. Set CJK_FONT to a font file."""
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parent
font = os.environ.get("CJK_FONT","/System/Library/Fonts/Hiragino Sans GB.ttc")
if Path(font).is_file():
    fm.fontManager.addfont(font)
    name = fm.FontProperties(fname=font).get_name()
else:
    name = next((f.name for f in fm.fontManager.ttflist if f.name in
                 ("Noto Sans CJK SC","Noto Sans CJK JP","Source Han Sans SC","Microsoft YaHei")), None)
    if not name:
        raise RuntimeError("Set CJK_FONT to a local Simplified Chinese font file")
plt.rcParams.update({"font.family":name,"axes.unicode_minus":False})
ink="#122d42"
teal="#007868"
blue="#245eb4"
pale="#edf2f6"
gray="#455d72"
red="#a93728"

def table(file,key):
    with (root/file).open() as f:
        return {r[key]: r for r in csv.DictReader(f)}

def frame(title, sub):
    f=plt.figure(figsize=(10,5.6),dpi=170,facecolor="white")
    ax=f.add_axes([0,0,1,1],xlim=(0,100),ylim=(0,56))
    ax.axis("off")
    def txt(x,y,s,size=13,c=ink,ha="left",weight="normal"):
        return ax.text(x,y,s,fontsize=size,color=c,ha=ha,va="center",fontweight=weight)
    def block(x,y,w,h,c,r=.7):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",facecolor=c,edgecolor="none"))
    txt(4.5,51,title,21,weight="bold")
    txt(4.5,45.6,sub,12,gray)
    return f,ax,txt,block

def save(fig,file):
    fig.canvas.draw()
    for t in fig.axes[0].texts:
        bb=t.get_window_extent(fig.canvas.get_renderer())
        assert bb.x0>4 and bb.y0>4 and bb.x1<fig.bbox.width-4 and bb.y1<fig.bbox.height-4,t.get_text()
    fig.savefig(root/file)
    plt.close(fig)

def duration(sec):
    m,s=divmod(round(sec),60)
    return f"{m} 分 {s:02d} 秒"

def build():
    data=table("build.csv","stage")
    def elapsed(key):
        assert data[key]["exit"]=="0"
        return float(data[key]["seconds"])
    a,b,c=map(elapsed,["main-tools","full-build","main-all"])
    f,ax,txt,block=frame("编译两个工具和全量构建，各用了多久？",
              "Jetson Orin Nano Super 8GB   /   b12233   /   CUDA 12.6   /   sm_87   /   Release   /   -j4")
    w=90/max(a,b)
    for y,k,s,color in [(33.8,"只编 llama-cli 和 llama-bench",a,teal),
                        (20.8,"默认全部目标",b,blue)]:
        txt(4.5,y+5.5,k,14,ink,weight="bold")
        block(4.5,y-2,s*w,5.1,color)
        txt(4.5+s*w-1.5,y+.55,duration(s),13,"white","right","bold")
    ax.plot([4.5,95],[14.8,14.8],color="#d5dfe8",lw=1)
    txt(4.5,11.2,"两次各从空构建目录开始，只计构建命令耗时。下载、解压、配置和运行测试另计。",12,gray)
    txt(4.5,6.5,"另一次在两个工具的基础上补齐默认目标，又用了 "+duration(c)+"。",12,gray)
    save(f,"build.png")

def kernels():
    data=table("cold.csv","binary")
    f,ax,txt,block=frame("在 Orin 上，哪些 CUDA 程序能运行？",
             "同一段写入 42 的测试内核   /   GPU 计算能力 8.7   /   CUDA 12.6   /   关闭 JIT 磁盘缓存")
    cols=[4.5,40,64,84]
    for j,h in enumerate(["可执行文件中包含的代码","正常加载","禁用 JIT","强制 JIT"]):
        txt(cols[j],40,h,12,gray,"center" if j else "left")
    labels=[("real87","仅 sm_87 机器码"),("real86","仅 sm_86 机器码"),
            ("virtual86","仅 compute_86 PTX"),("both86","sm_86 机器码 + PTX"),
            ("fallback","默认八项架构组合")]
    for i,(k,label) in enumerate(labels):
        y=34.6-5.55*i
        txt(4.5,y,label,12.2)
        for j,mode in enumerate(["run","nojit","forcejit"],1):
            ok=data[k][mode]=="ok"
            x=cols[j]
            block(x-8.4,y-2.2,16.8,4.4,"#e0f3ed" if ok else "#fcebe6")
            txt(x,y,"通过" if ok else "错误 "+data[k][mode],12,teal if ok else red,"center","bold")
    txt(4.5,6.8,"209 表示没有适用的内核映像，223 表示禁用了 PTX 即时编译。",11.7,gray)
    txt(4.5,3.2,"此处只测试单个内核。完整的 llama.cpp CUDA 构建使用架构 87。",11.7,gray)
    save(f,"kernels.png")

if __name__=="__main__":
    build()
    kernels()
