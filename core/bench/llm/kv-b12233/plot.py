"""Generate both charts from the CSV files. Use CJK_FONT to change the font."""
import csv
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

root = Path(__file__).resolve().parent
font = os.getenv('CJK_FONT', '/System/Library/Fonts/Hiragino Sans GB.ttc')
ink, muted, blue, rust, line = '#102c40', '#486475', '#146d92', '#b44a1b', '#d8e4ea'


def read(name, index):
    with (root / name).open() as f:
        return {(r['model'], r['type'], int(r[index])): r for r in csv.DictReader(f)}


def canvas():
    global fig, ax
    fig = plt.figure(figsize=(12, 7), dpi=100, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(700, 0))
    ax.axis('off')


def label(x, y, s, size=18, color=ink, ha='left'):
    ax.text(x, y, s, color=color, va="center", ha=ha,
            fontproperties=FontProperties(fname=font, size=size))


def save(name):
    fig.canvas.draw()
    for t in ax.texts:
        box = t.get_window_extent()
        assert box.x0 > 0 and box.x1 < 1200 and box.y0 > 0 and box.y1 < 700, t
    fig.savefig(root / name, dpi=100 if name.endswith('jpg') else 150,
                pil_kwargs={'quality': 96} if name.endswith('jpg') else {})
    plt.close(fig)


mem = read('memory.csv', 'capacity')
canvas()
limit = float(mem['7b', 'f16', 4096]['cuda_kv_MiB'])
label(54, 64, f'7B 换成 Q8_0，原来的 {limit:g} MiB 够用吗？', 32)
label(56, 130, 'Qwen2.5-7B-Instruct   /   单序列   /   只算 CUDA0 KV 缓冲区', 19, muted)
label(56, 205, '窗口（token）', 16, muted)
label(270, 205, '比 4K FP16 少占', 16, blue)
label(690, 205, '比 4K FP16 多占', 16, rust)
label(1140, 205, '分配量（MiB）', 16, muted, 'right')
center = 493
ax.plot([center]*2, [230, 577], lw=1.8, color=ink)
for i,n in enumerate((4096,7680,7936,8192)):
    y = 267+i*90
    kind = 'f16' if n==4096 else 'q8_0'
    size = float(mem['7b',kind,n]['cuda_kv_MiB'])
    delta = size-limit
    c = blue if delta<0 else (rust if delta>0 else muted)
    label(56,y,f'{n:,}',21)
    label(173,y,'FP16' if n==4096 else 'Q8_0',18,muted)
    label(1122,y,f'{size:.2f}',21,ink,'right')
    if delta:
        end = center+delta*28
        ax.plot([center,end],[y,y],color=c,lw=22,solid_capstyle='butt')
        label(end+(15 if delta>0 else -15),y,f'{delta:+.2f}',19,c,'left' if delta>0 else 'right')
    else:
        label(center+15,y,'基准',17,muted)
label(56,637,'按日志显示值计算差额，另需给模型权重和计算缓冲区留空间。',17,muted)
save('budget.png')

speed = read('speed.csv', 'depth')
canvas()
label(54, 64, '已有 8K 历史时，两款模型用 Q8_0 生成都更慢', 30)
label(56, 130, 'Jetson Orin Nano Super 8GB   /   llama.cpp b12233   /   每组生成 128 个 token，重复 3 次', 16, muted)
for col, m in enumerate(('3b','7b')):
    x = 56+col*568
    label(x, 206, 'Qwen2.5-'+m.upper(), 22)
    label(x+220, 206, '生成速度（tok/s）', 16, muted)
    for j,d in enumerate((0,4096,8192)):
        y = 294 + 115*j
        label(x, y, ['空历史','4K 历史','8K 历史'][j], 17)
        for t,dy,c in [('f16',-21,blue),('q8_0',21,rust)]:
            v = float(speed[m,t,d]['tg128_tok_s'])
            end = x+123+v*12
            ax.plot([x+123,end],[y+dy,y+dy],color=c,lw=18,solid_capstyle='butt')
            label(end+12,y+dy,f'{v:.2f}',17,c)
label(56, 635,'■  FP16',18,blue)
label(215,635,'■  Q8_0',18,rust)
label(385,635,'K 和 V 同时切换。8K 指生成前已有 8,192 个 token。',17,muted)
save('speed.png')

fig = plt.figure(figsize=(12, 6.75), dpi=100, facecolor='#0e1926')
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(675, 0))
ax.axis('off')
white, pale, gold, mint = '#f7f9ff', '#b6c7d9', '#ffb556', '#83dec4'
saved = float(mem['7b','f16',8192]['cuda_kv_MiB']) - float(mem['7b','q8_0',8192]['cuda_kv_MiB'])
pct = abs(float(speed['7b','q8_0',8192]['change_pct']))
label(64,68,'JETSON ORIN NANO SUPER 8GB    /    llama.cpp    /    Qwen2.5-7B',18,pale)
ax.plot([64,175],[119,119],lw=4,color=gold)
label(60,212,'KV 缓存量化',52,white)
label(60,355,f'8K 窗口省 {saved:g} MiB',56,mint)
label(60,477,f'8K 历史下生成速度下降 {pct:.2f}%',39,white)
label(64,600,'FP16  →  Q8_0     /     K 和 V 同时量化',20,pale)
label(1130,600,'拓知 Tactix',21,gold,'right')
save('cover.jpg')
