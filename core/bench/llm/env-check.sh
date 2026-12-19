#!/bin/bash
# 测速前环境自检 —— 四条全绿，数字才可比
# 用法: ./env-check.sh

ok=0; bad=0
check() {  # $1=名称  $2=实际  $3=期望  $4=说明
  if [ "$2" = "$3" ]; then
    printf "  ✅ %-22s %s\n" "$1" "$2"
    ok=$((ok+1))
  else
    printf "  ❌ %-22s %s   (期望 %s%s)\n" "$1" "$2" "$3" "${4:+，$4}"
    bad=$((bad+1))
  fi
}

echo "=== Jetson 测速环境自检 ==="
echo

CPU_MIN=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)
CPU_MAX=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)
GPU_MAX=$(cat /sys/devices/platform/17000000.gpu/devfreq_dev/max_freq)
MEM_AVAIL=$(free -m | awk 'NR==2{print $7}')
TJ=$(awk '{printf "%d", $1/1000}' /sys/class/thermal/thermal_zone8/temp)

echo "[1] 频率锁定"
check "cpu_min == cpu_max" "$CPU_MIN" "$CPU_MAX" "先跑 sudo jetson_clocks"
check "cpu_max"  "$CPU_MAX"  "1728000"
check "gpu_max"  "$GPU_MAX"  "1020000000"
echo

echo "[2] 显存占用"
MLC_CT=$(docker ps -q --filter ancestor=docker.m.daocloud.io/dustynv/mlc:0.20.0-r36.4.0 2>/dev/null | wc -l)
if [ "$MLC_CT" -eq 0 ]; then
  printf "  ✅ %-22s %s\n" "无残留 MLC 容器" "0"
  ok=$((ok+1))
else
  printf "  ❌ %-22s %s   (docker kill 掉再测)\n" "残留 MLC 容器" "$MLC_CT"
  bad=$((bad+1))
fi

echo
echo "[3] 可用内存"
if [ "$MEM_AVAIL" -ge 5000 ]; then
  printf "  ✅ %-22s %s MiB\n" "可用内存" "$MEM_AVAIL"
  ok=$((ok+1))
else
  printf "  ⚠️  %-22s %s MiB   (低于本脚本的基准准备值，请查看实际负载和 Swap，不能据此判定 OOM)\n" "可用内存" "$MEM_AVAIL"
  bad=$((bad+1))
fi

echo
echo "[4] 现场读数（人工记录）"
printf "  tj = %s°C   PWM = %s/255   RPM = %s\n" \
  "$TJ" "$(cat /sys/class/hwmon/hwmon0/pwm1)" "$(cat /sys/class/hwmon/hwmon2/rpm)"
echo "  ⚠️ 别忘了记室温 —— 缺了室温，所有温度数字都无法比较"
echo

echo "=== 结果: $ok 项通过, $bad 项异常 ==="
[ "$bad" -eq 0 ] && echo "环境 OK，可以开始测速" || echo "先修完再测，否则数字不可比"
exit "$bad"
