from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
root = Path(__file__).parent
plt.rcParams['font.family'] = ['Hiragino Sans GB', 'Noto Sans CJK SC', 'DejaVu Sans']
ink='#1f2d3d'
gray='#4a6077'
fig,ax=plt.subplots(figsize=(10,4.65),dpi=180)
fig.subplots_adjust(left=.26,right=.94,bottom=.20,top=.74)
fig.text(.055,.89,'Qwen2.5-7B 启动时，哪一项配置最影响内存？',size=20,color=ink)
fig.text(.055,.802,'Jetson Orin Nano Super 8GB   /   MLC-LLM 0.20.0   /   local 模式   /   q4f16_1',size=11,color=gray)
rows=list(csv.DictReader((root/'results.csv').open()))
ax.set(xlim=(0,3990),ylim=(-.7,3.8))
ax.axis('off')
for x,label in [(-1080,'批大小上限'),(-490,'分块'),(0,'临时缓冲区估算值（MB）')]:
    ax.text(x,3.67,label,color=gray,size=11,va='center')
for i,r in enumerate(rows):
    y=3-i
    val=float(r['temp_excl_kv_aux_MB'])
    ok=r['status']=='OK'
    color='#267399' if ok else '#bd5525'
    ax.barh(y,val,height=.49,color=color)
    ax.text(-850,y,r['compile_batch'],ha='center',va='center',size=13,color=ink)
    ax.text(-400,y,r['prefill'],ha='center',va='center',size=13,color=ink)
    ax.text(val+75,y,f'{val:,.1f}',va='center',size=13,color=ink)
    ax.text(3980,y,'可对话' if ok else 'OOM',va='center',ha='right',size=12,color=color)
ax.axhline(1.5,color='#d6e0e7',lw=.8,clip_on=False,xmin=-.27)
fig.text(.055,.115,'分块单位为 token。四组均重新编译，启动时统一扣除 KV 辅助工作区，不含权重与 KV 缓存。',size=10,color=gray)
fig.text(.055,.056,'批大小上限为 80 时，local 模式按最多 4 条序列估算。成功启动后只发一条请求。',size=10,color=gray)
fig.savefig(root/'cases.png')
