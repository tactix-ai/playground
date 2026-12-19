"""Generate graphs from requests.csv on macOS (Hiragino Sans GB)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
root=Path(__file__).resolve().parent
font="/System/Library/Fonts/Hiragino Sans GB.ttc"
fm.fontManager.addfont(font)
plt.rcParams["font.family"]=fm.FontProperties(fname=font).get_name()
rows=list(csv.DictReader((root/"requests.csv").open()))
def figure(keys,labels,heading,subtitle,output):
    groups=[[x for x in rows if (x['run'],x['model'])==k] for k in keys]
    if not all(len(g)==5 for g in groups): return
    fig,axes=plt.subplots(1,2,figsize=(10,4.35),dpi=160)
    fig.subplots_adjust(left=.15,right=.945,top=.69,bottom=.19,wspace=.56)
    ink="#163651"
    fig.text(.045,.865,heading,color=ink,size=19,weight='bold')
    fig.text(.045,.775,subtitle,color='#43627a',size=11)
    for ax,field,unit,title,c in zip(axes,['duration_s','energy_J'],['s','J'],
                                      ['平均请求耗时','平均输入电能'],['#266aaf','#008379']):
        values=[sum(float(x[field]) for x in g)/5 for g in groups]
        ax.barh(range(3),values,height=.43,color=c)
        ax.set_yticks(range(3),labels,size=11,color=ink)
        ax.set_xlim(0,max(values)*1.4)
        ax.set_ylim(2.55,-.55)
        ax.set_xticks([])
        ax.tick_params(length=0,pad=7)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_title(title,loc='left',color=ink,size=12)
        for y,v in enumerate(values):
            ax.text(v+max(values)*.04,y,f'{v:.2f} {unit}',va='center',color=ink,size=11)
    fig.text(.045,.065,'每组 5 次  ·  VDD_IN 按请求时间积分  ·  包含预填充和本地传输，排除模型加载与空闲间隔',size=10,color='#43627a')
    fig.savefig(root/output)
    plt.close(fig)
figure([('maxn',m) for m in ['1.5b','3b','7b']],['1.5B','3B','7B'],
       '生成 128 个 token，三款模型各用多少电？',
       'Jetson Orin Nano Super 8GB   /   MAXN_SUPER   /   Qwen2.5 Q4_K_M   /   llama.cpp b12233','energy.png')
figure([('mode-'+str(i),'7b') for i in range(3)],['15W','25W','MAXN_SUPER'],
       '同一款 7B，三档功耗模式各跑 128 个 token',
       'Jetson Orin Nano Super 8GB   /   Qwen2.5-7B Q4_K_M   /   llama.cpp b12233','modes.png')

# Four points per setting. Use full-precision values before formatting the means.
from statistics import mean
speed=list(csv.DictReader((root/'mlc.csv').open()))
fig,ax=plt.subplots(figsize=(10,4.55),dpi=160)
fig.subplots_adjust(left=.23,right=.83,top=.73,bottom=.215)
ink='#163651'
fig.text(.045,.87,'同样四条短输入，改分块和优化级别能快多少？',size=18,color=ink)
fig.text(.045,.785,'Qwen2.5-7B  /  MLC 0.20.0  /  q4f16_1  /  上下文 2,048  /  每条生成 128 个 token',size=11,color='#43627a')
for i,(name,label) in enumerate([('repro','256    O2'),('default','512    O2'),('o3','512    O3'),('session','1,024    O2')]):
    values=[float(r['decode_tps']) for r in speed if r['setting']==name and r['i']!='0']
    assert len(values)==4
    ax.plot([min(values),max(values)],[i,i],lw=2,color='#b4c9df')
    ax.scatter(values,[i-.12,i-.04,i+.04,i+.12],s=44,color='#266aaf',zorder=3,edgecolors='white')
    ax.text(16.046,i,label,ha='right',va='center',size=12,color=ink)
    ax.text(16.252,i,f'{mean(values):.2f} tok/s',va='center',size=12,color=ink,weight='bold')
ax.set_xlim(16.05,16.24)
ax.set_xticks([16.05,16.10,16.15,16.20])
ax.set_ylim(3.46,-.46)
ax.set_yticks([])
ax.set_axisbelow(True)
ax.grid(axis='x',color='#dce6ee')
ax.tick_params(length=0,colors=ink,pad=6)
for sp in ax.spines.values(): sp.set_visible(False)
fig.text(.045,.045,'横轴为局部放大的解码速度（tok/s）。每个点对应一条续写，右侧为四条均值。',color='#43627a',size=10)
fig.savefig(root/'mlc.png')
plt.close(fig)
