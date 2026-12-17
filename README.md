# SuperMimic on EngineAI T800

Experiments that port [SuperMimic](https://github.com/HybridRobotics/supermimic), which trains a humanoid whole-body motion tracker through one differentiable world model, from Unitree G1 to the EngineAI T800 (25 DoF, 85 kg).

## Layout

| Path | Contents |
|---|---|
| `supermimic/` | SuperMimic fork, branch `t800-support`: T800 tasks, env-driven world-model reward, `--runner.resume-dir` |
| `mjlab_research/` | mjlab fork, branch `t800-support`: T800 robot asset, `Mjlab-Tracking-Flat-EngineAI-T800`, `csv_to_npz --robot t800` |
| `scripts/run_demo.sh` | training launcher (env vars `TASK`, `GPU`, `NUM_ENVS`, `ITERS`, `RUN_NAME`, `WANDB_MODE`) |
| `eval/evaluate.py` | evaluation in the real MuJoCo sim: full-clip tracking, robustness under DR and pushes, world-model open-loop error |
| `eval/render_video.py` | side-by-side video: policy in MuJoCo vs the reference motion |
| `eval/make_t800_xml.py` | builds the mjlab T800 MJCF from EngineAI GMR assets |
| `eval/check_t800.py` | sanity check for the T800 env: PD hold plus reference playback |
| `gmr/` | headless LAFAN1 BVH to T800 retargeting (EngineAI GMR), batch CSV to npz, per-clip quality report |
| `motions/*.txt` | train and holdout clip lists |
| `results/` | evaluation JSONL for every run |
| `data/motions/` | all motions used: EngineAI official T800 dance, G1 LAFAN1 run1_subject5, LAFAN1 retargeted to T800 (77 CSV + npz and per-clip quality) |
| `data/lafan1_raw/` | LAFAN1 BVH source files |
| `figures/` | preview frames |

Checkpoints are on ModelScope; see that model card for details.

## Setup

```bash
git clone <this repo> ws && cd ws
# supermimic expects mjlab_research as a sibling directory
cd supermimic && uv sync
```

## Pipeline

1. Retarget: `gmr/retarget_lafan1.py <bvh> <out.csv>` (needs the EngineAI GMR env). Then run `gmr/csv_batch_to_npz.py <csv_dir> <npz_dir>`, which also writes `quality.json` (soft-limit violations, self-collision, foot height, airborne fraction).
2. Train: `TASK=SuperMimic-GenCoord-T800 NUM_ENVS=4096 ITERS=100000 scripts/run_demo.sh --motion-file a.npz,b.npz,...`
3. Evaluate: `eval/evaluate.py --task SuperMimic-GenCoord-T800 --wandb-path <run> --ckpt-dir <dir> --motion-file <npz> --mode full|robust`

## Results (T800, GenCoord)

Body pos err is the mean per-body position error in the full-clip rollout. Robust fall % is the fraction of episodes that end in a fall under domain randomisation, pushes and observation noise.

| Training data | Clip | Set | Body pos err | Robust fall % |
|---|---|---|---|---|
| official dance, 20 s, 15k steps | dance_t800 | train | 1.9 cm | 0.05 |
| 4 min (4 x 1-min segments), 40k steps | walk3 / run1_s5 / dance1_s2 / fight1_s5 | holdout | 5.1 / 10.3 / 14.9 / 15.7 cm | 0.1 / 7.5 / 8.5 / 1.8 |
| 96 min (25 clips), 100k steps | walk3 / run1_s5 / dance1_s2 / fight1_s5 | holdout | 4.7 / 8.3 / 7.6 / 6.1 cm | 0.05 / 0.9 / 1.1 / 0.2 |

Going from 4 to 96 minutes of data roughly halves the error on unseen performers of the same motion classes. The remaining failure is a fast jump in fight1_s5 (about 27 cm of pelvis lift at about 3 m/s).

## Notes

- The T800 actuator gains and armature follow EngineAI's Isaac Lab config. The official 1 to 3 step actuator delay is not modelled yet.
- These are the standard T800 model (`t800/`), not the T800 Pro.
- Data licences: LAFAN1 is CC BY-NC-ND 4.0 (non-commercial), and EngineAI assets are BSD-3. The motion data (retargeted and raw) is included in this private repository; keep it private, since LAFAN1's licence forbids redistribution.
