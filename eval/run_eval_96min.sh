#!/bin/bash
# Wait for the 96-min T800 training to finish, then evaluate train/holdout clips.
cd /root/rivermind-data
while ps aux | grep -q "[s]upermimic/scripts/train.py SuperMimic-GenCoord-T800"; do sleep 60; done
sleep 60   # let W&B finish uploading
cd supermimic
W=jzx005xyz-sustech/supermimic/ou2l6ve2
C=$(ls -d logs/SuperMimic-GenCoord-T800/*/ | tail -1)
E=/root/rivermind-data/eval; O=$E/t800_96min; SEG=/root/rivermind-data/motions/t800/lafan1_seg; FULL=/root/rivermind-data/motions/t800/lafan1_npz
echo "ckpt $C  start $(date +%T)"
: > $O/results.jsonl
run() { # tag motion_file mode nenv
  timeout 3000 .venv/bin/python $E/evaluate.py --task SuperMimic-GenCoord-T800 --wandb-path $W --ckpt-dir $C --motion-file $2 --mode $3 --num-envs $4 --steps 1500 > $O/$1_$3.log 2>&1
  r=$(grep -h RESULT_JSON $O/$1_$3.log | sed 's/RESULT_JSON //'); [ -z "$r" ] && echo "FAIL $1 $3" || echo "{\"tag\":\"$1\",${r:1}" >> $O/results.jsonl
}
# 1) same 1-min segments as the 4-min run (direct comparison)
for c in walk1_subject2 run1_subject2 dance2_subject1 fight1_subject2 walk3_subject2 run1_subject5 dance1_subject2 fight1_subject5; do
  run seg_$c $SEG/${c}_20s.npz full 32; run seg_$c $SEG/${c}_20s.npz robust 2048; echo "seg $c $(date +%T)"; done
# 2) full-length holdout clips
for c in walk3_subject2 run1_subject5 dance1_subject2 fight1_subject5; do
  run full_$c $FULL/$c.npz full 32; run full_$c $FULL/$c.npz robust 2048; echo "full $c $(date +%T)"; done
# 3) videos of holdout segments
for c in dance1_subject2 fight1_subject5; do
  MUJOCO_GL=egl timeout 900 .venv/bin/python $E/render_video.py --task SuperMimic-GenCoord-T800 --wandb-path $W --ckpt-dir $C --motion-file $SEG/${c}_20s.npz --out $O/$c.mp4 --seconds 20 > $O/render_$c.log 2>&1; done
echo "ALL_DONE $(date +%T)"
