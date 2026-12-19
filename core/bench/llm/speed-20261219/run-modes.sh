#!/bin/bash
# Run as the normal SSH user. Only NVIDIA mode and clock commands need sudo.
set -eu
cd "$(dirname "$0")"
echo "先验证 sudo，密码输入时不显示字符。验证后自动排队。"
sudo -v
exec 9>run.lock
until flock -n 9; do
  echo "等待其他测试释放 GPU，请保持终端打开…"
  sleep 30
  sudo -v
done
[[ $(nvpmodel -q | tail -1) == 2 ]] || exit 1
echo "开始三档测试"
restore(){
  sudo nvpmodel -m 2 && sudo jetson_clocks && sudo jetson_clocks --show >restore.log
}
trap restore EXIT
for mode in 0 1 2; do
  sudo nvpmodel -m "$mode"
  sudo jetson_clocks
  sudo jetson_clocks --show >"clocks-$mode.log"
  [[ $(nvpmodel -q | tail -1) == "$mode" ]]
  sleep 10
  echo "mode $mode"
  TAGS=7b ONLY_ENERGY=yes bash llama.sh "mode-$mode"
  grep 'total tok' "mode-$mode/session.log"
done
