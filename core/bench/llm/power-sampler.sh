#!/bin/bash
OUT=$1
rm -f /tmp/stop_sampling
echo "ts,v_in,i_in,v_cg,i_cg" > "$OUT"
while [ ! -f /tmp/stop_sampling ]; do
  v1=$(cat /sys/class/hwmon/hwmon1/in1_input 2>/dev/null)
  c1=$(cat /sys/class/hwmon/hwmon1/curr1_input 2>/dev/null)
  v2=$(cat /sys/class/hwmon/hwmon1/in2_input 2>/dev/null)
  c2=$(cat /sys/class/hwmon/hwmon1/curr2_input 2>/dev/null)
  echo "$(date +%s.%N),$v1,$c1,$v2,$c2" >> "$OUT"
  sleep 0.5
done
