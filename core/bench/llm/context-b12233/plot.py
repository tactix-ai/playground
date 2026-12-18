"""Run python3 plot.py from the directory containing results.csv."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

root = Path(__file__).resolve().parent
font = "/System/Library/Fonts/Hiragino Sans GB.ttc"
ink, muted, blue, rust = "#102c40", "#486475", "#146d92", "#b44a1b"
white, pale, gold, mint = "#f7f9ff", "#b6c7d9", "#ffb556", "#83dec4"
data = {(r["model"], r["metric"], int(r["tokens"])): r
        for r in csv.DictReader((root / 'results.csv').open())}

def kv(name, length):
    return int(float(data[name, "KV_MiB", length]["mean"]))

def canvas(height=700, bg="white"):
    global fig, ax
    fig = plt.figure(figsize=(12, height/100), dpi=100, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(height, 0))
    ax.axis("off")

def label(x, y, message, size, color=ink, align="left"):
    ax.text(x, y, message, color=color, va="center", ha=align,
            fontproperties=FontProperties(fname=font, size=size))

def bar(x, y, width, color, lw):
    ax.plot([x, x + width], [y, y], color=color, lw=lw, solid_capstyle="butt")

def save(name):
    fig.canvas.draw()
    for item in ax.texts:
        box = item.get_window_extent()
        assert box.x0 > 0 and box.x1 < 1200 and box.y0 > 0 and box.y1 < fig.bbox.height, item
    fig.savefig(root / name, dpi=100 if name.endswith('jpg') else 150,
                pil_kwargs={'quality': 96} if name.endswith('jpg') else {})
    plt.close(fig)

canvas(675, "#0e1926")
label(64, 64, "JETSON ORIN NANO SUPER 8GB    /    llama.cpp    /    Qwen2.5-7B", 17, pale)
bar(64, 102, 100, gold, 3)
label(60, 193, "上下文从 4K 开到 8K", 52, white)
delta = kv("7b",8192) - kv("7b",4096)
label(60, 305, f"KV 缓存多占 {delta} MiB", 52, gold)
for i, n in enumerate([4096,8192]):
    y = 426 + 79*i
    label(66, y, f"{n//1024}K", 22, white)
    width = kv("7b", n)*1.68
    bar(165, y, width, mint if i == 0 else gold, 24)
    label(192+width, y, f"{kv('7b',n)} MiB", 21, white)
label(66, 615, "拓知 Tactix    /    智能不该锁在云上", 15, pale)
label(1134, 615, "Q4_K_M 权重    ·    FP16 缓存", 15, pale, "right")
save("cover.jpg")

canvas(730)
label(55, 64, "同样开到 8K，3B 和 7B 各占多少 KV 缓存？", 31)
label(56, 124, "Qwen2.5-Instruct   /   Q4_K_M 权重   /   K 和 V 均为 FP16   /   单序列", 17, muted)
for i, length in enumerate((2048,4096,8192)):
    y = 220+155*i
    label(56, y+25, f"{length:,}", 24)
    for j, (model, color) in enumerate([("3b",blue), ("7b",rust)]):
        amount = kv(model,length)
        yy = y+50*j
        label(195, yy, model.upper(), 17, color)
        bar(260, yy, amount*1.56, color, 22)
        label(280+amount*1.56, yy, f"{amount} MiB", 18, color)
bar(56, 644, 1080, "#d7e1e6", 1)
label(56, 682, "左列为窗口容量（token）。条形只计 KV 缓冲区，不含权重和计算缓冲区。", 16, muted)
save("memory.png")

canvas(620)
label(55, 62, "已有 8K 历史后，哪一步降速更多？", 31)
label(56, 123, "相对同一模型空历史时的吞吐量降幅   /   条形越长，降幅越大", 17, muted)
for i, model in enumerate(["3b","7b"]):
    label(56, 251+173*i, model.upper(), 27)
    for j,(metric, title, color) in enumerate([("pp512","预填充 512",rust),("tg128","生成 128",blue)]):
        yy = 218+173*i+64*j
        pct = -float(data[model,metric,8192]["change_pct"])
        label(167, yy, title, 18, color)
        bar(344, yy, pct*23, color, 24)
        label(368+pct*23, yy, f"{pct:.1f}%", 19, color)
bar(56, 523, 1080, "#d7e1e6", 1)
label(56, 564, "Jetson Orin Nano Super 8GB   /   llama.cpp b12233   /   3B 重复 5 次，7B 重复 3 次", 16, muted)
save("speed.png")
