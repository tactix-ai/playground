#!/bin/bash
# 自录中文测试集（术语 / 远场 / 噪声 / 语速）
#
# 用法：
#   ./record-terms.sh            # 从头录，已录过的自动跳过
#   ./record-terms.sh --list     # 只打印台词
#   DUR=12 ./record-terms.sh     # 每条最长 12 秒
#   DEV=plughw:0,0 ./record-terms.sh
#
# 产物：~/asr_terms/t01.wav … + manifest.csv（格式与 AISHELL 一致，评测脚本直接吃）
#
# 注意事项（直接影响结论有效性）：
#   - 每条只录一句话，说完就停，别补「嗯」「啊」
#   - 参考文本 = 你**实际说出口**的字，不是你想说的话
#   - 同一句话在「近场 / 远场 / 噪声」三种条件下各录一遍，才有对照

set -u
DEV=${DEV:-plughw:CARD=ArrayUAC10,DEV=0}
OUT=${OUT:-$HOME/asr_terms}
DUR=${DUR:-8}
MAN="$OUT/manifest.csv"
mkdir -p "$OUT"
[ -f "$MAN" ] || printf 'Audio:FILE,Text:LABEL\n' > "$MAN"

# id|分组|参考文本|提示
PROMPTS=(
"t01|A 近场·技术词汇|帮我用 TensorRT 跑一下 YOLOv11 的模型|距麦克风 30-50cm，正常语速"
"t02|A 近场·技术词汇|Jetson 上这个 llama.cpp 编译要多久|同上"
"t03|A 近场·技术词汇|把 CUDA 的版本号和 JetPack 版本报一下|同上"
"t04|A 近场·技术词汇|Qwen 2.5 的 7B 模型转成 GGUF 格式|同上"
"t05|A 近场·数字单位|生成速度是每秒 13.6 个 token，功耗 15 瓦|数字读清楚，别吞字"
"t06|A 近场·数字单位|这个模型占 4.36 GB，还剩 2.3 GB 内存|同上"
"f01|B 远场·2 米外|帮我用 TensorRT 跑一下 YOLOv11 的模型|和 t01 同一句，站到 2 米外，正常音量别喊"
"f02|B 远场·2 米外|Jetson 上这个 llama.cpp 编译要多久|和 t02 同一句，同上"
"n01|C 噪声·开风扇|帮我用 TensorRT 跑一下 YOLOv11 的模型|和 t01 同一句，把风扇对着麦克风开"
"n02|C 噪声·开风扇|Jetson 上这个 llama.cpp 编译要多久|和 t02 同一句，同上"
"s01|D 语速|打开语音助手然后开始录音|比平时快一点，但别含糊"
"s02|D 语速|今天的温度是多少|压低音量，像自言自语"
)

if [ "${1:-}" = "--list" ]; then
  for p in "${PROMPTS[@]}"; do IFS='|' read -r id sec text hint <<<"$p"
    printf "%s | %s | %s | %s\n" "$id" "$sec" "$text" "$hint"; done
  exit 0
fi

echo "设备: $DEV    最长 ${DUR}s/条    输出: $OUT"
echo "建议：房间安静、关掉音乐；C 组再开风扇。说话别贴麦，气流会爆音。"
echo

for p in "${PROMPTS[@]}"; do
  IFS='|' read -r id sec text hint <<<"$p"
  wav="$OUT/$id.wav"

  if [ -f "$wav" ] && grep -q "\"$wav\"" "$MAN" 2>/dev/null; then
    echo "跳过 $id（已录）"
    continue
  fi

  while true; do
    echo "──────────────────────────────────────────"
    echo "[$id] $sec"
    echo "  $hint"
    echo "  请说：$text"
    echo -n "  ⏺  3 秒后开始（最长 ${DUR}s）… "
    sleep 1; echo -n "2… "; sleep 1; echo -n "1… "; sleep 1
    echo "开始"
    arecord -q -D "$DEV" -f S16_LE -r 16000 -c 1 -d "$DUR" "$wav" 2>/dev/null
    dur=$(soxi -D "$wav" 2>/dev/null || echo 0)
    stats=$(sox "$wav" -n stat 2>&1)
    max=$(echo "$stats" | awk -F: '/Maximum amplitude/{gsub(/ /,"",$2);print $2}')
    durf=$(awk "BEGIN{printf \"%.1f\", ${dur:-0}}")
    maxf=$(awk "BEGIN{printf \"%.2f\", ${max:-0}}")
    echo "  录到 ${durf}s，峰值 ${maxf}"
    if awk "BEGIN{exit !(${max:-0} < 0.03)}"; then
      echo "  ⚠️  太小声了（峰值 < 0.03），建议重录"
    fi
    if awk "BEGIN{exit !(${max:-0} > 0.95)}"; then
      echo "  ⚠️  可能爆音（峰值 > 0.95），离远一点重录"
    fi
    echo -n "  [回车] 保存  [p] 回放  [r] 重录  [s] 跳过  [q] 退出 > "
    read -r ans
    case "${ans:-}" in
      p|P) aplay -q -D "$DEV" "$wav" 2>/dev/null || aplay -q "$wav" 2>/dev/null || echo "  （无回放设备）";;
      r|R) continue;;
      s|S) rm -f "$wav"; echo "  已跳过 $id"; break;;
      q|Q) echo "已退出。重新运行会从没录完的继续。"; exit 0;;
      *) printf '"%s","%s"\n' "$wav" "$text" >> "$MAN"; echo "  ✅ 已保存 $wav"; break;;
    esac
  done
done

echo
echo "完成。清单：$MAN"
wc -l < "$MAN" | xargs -I{} echo "共 {} 行（含表头）"
echo "下一步：把 ~/asr_terms 和 manifest.csv 留在机器上，跑 bench-asr-terms.py 评估。"
