#!/bin/bash
# SuperMimic sample training (local motion file, W&B online by default; set WANDB_MODE=offline to disable)
cd /root/rivermind-data/supermimic
WANDB_MODE=${WANDB_MODE:-online} CUDA_VISIBLE_DEVICES=${GPU:-0} .venv/bin/python src/supermimic/scripts/train.py \
  ${TASK:-SuperMimic-GenCoord-G1} \
  --motion-file /root/rivermind-data/motions/run1_subject5.npz \
  --num-envs ${NUM_ENVS:-1024} \
  --runner.run-name ${RUN_NAME:-demo} \
  --runner.max-iterations ${ITERS:-2000} \
  --runner.save-interval 500 "$@"
