#!/bin/bash
set -eu
echo ts,rpm,tj_mC
for ((i=0;i<=60;i+=5)); do
  echo "$(date +%s.%N),$(cat /sys/class/hwmon/hwmon2/rpm),$(cat /sys/class/thermal/thermal_zone8/temp)"
  if ((i<60)); then sleep 5; fi
done
