from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
p=Path(__file__).parent
plt.rcParams['font.family']=['Hiragino Sans GB', 'Noto Sans CJK SC', 'DejaVu Sans']
fig,axes=plt.subplots(2,figsize=(10,5.7),dpi=170,sharex=True,gridspec_kw={'height_ratios':[2,1]})
fig.subplots_adjust(left=.10,right=.96,bottom=.18,top=.78,hspace=.22)
ink='#1f2d3d'
fig.text(.055,.90,'Jetson 8GB 跑 Qwen2.5-7B，整机用了多少内存？',size=20,color=ink)
fig.text(.055,.832,'Orin Nano Super   /   MLC-LLM 0.20.0   /   q4f16_1   /   batch 1   /   prefill 512',size=11,color='#516477')
raw=(p/'original-tegrastats.log').read_text()
for ax,key,color,limit in zip(axes,['RAM','SWAP'],['#2f6fae','#cc5a12'],[8000,600]):
 y=list(map(int,re.findall(key+r' (\d+)/',raw)))
 x=[i*.5 for i in range(len(y))]
 peak=max(y)
 print(key,len(y),peak)
 ax.fill_between(x,y,color=color,alpha=.12)
 ax.plot(x,y,color=color,lw=2.5)
 ax.set(xlim=(0,x[-1]),ylim=(0,limit),ylabel=key+' (MB)')
 ax.spines[:].set_visible(False)
 ax.grid(axis='y',color='#e2e8ee')
 ax.tick_params(length=0,pad=6,colors=ink)
 ax.scatter(x[y.index(peak)],peak,color=color,zorder=3)
 ax.text(6.9,limit*.82,f'采样最高值  {peak:,} MB',color=color,fontsize=12)
axes[-1].set_xlabel('距首次采样的时间（秒）',labelpad=6)
fig.text(.055,.035,'数据来源   tegrastats 每 0.5 秒采样一次，覆盖容器启动、单次问答和退出。整机数据包含系统及其他进程。',size=9,color='#516477')
fig.savefig(p/'memory.png')
