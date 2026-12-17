#!/bin/bash
# Stop the T800 run once the step-50000 checkpoint is saved and uploaded.
LOG=/root/rivermind-data/t800_dance_gencoord.log
until grep -q "Learning iteration 5020/" $LOG; do
  pgrep -f "scripts/train.py SuperMimic-GenCoord-T800" >/dev/null || { echo "EXITED_EARLY"; exit 1; }
  sleep 10
done
PID=$(pgrep -f "python src/supermimic/scripts/train.py SuperMimic-GenCoord-T800")
kill -INT $PID
for i in $(seq 1 60); do pgrep -f "scripts/train.py SuperMimic-GenCoord-T800" >/dev/null || break; sleep 5; done
pkill -f "scripts/train.py SuperMimic-GenCoord-T800" && echo "FORCE_KILLED"
echo "STOPPED $(date)"
ls -la --time-style=+%H:%M /root/rivermind-data/supermimic/logs/SuperMimic-GenCoord-T800/*/
