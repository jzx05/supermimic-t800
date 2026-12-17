"""Headless LAFAN1 BVH -> EngineAI T800 retargeting with GMR; writes mjlab-style CSV.

CSV row: root_pos(3), root_quat xyzw(4), 25 joint positions in SDK order (30 fps).
"""
import sys, time
import numpy as np
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.utils.lafan1 import load_bvh_file

bvh, out = sys.argv[1], sys.argv[2]
frames, height = load_bvh_file(bvh, format="lafan1")
gmr = GMR(src_human="bvh_lafan1", tgt_robot="engineai_t800", actual_human_height=height)
t0 = time.time(); rows = []
for f in frames:
  q = gmr.retarget(f)
  rows.append(np.concatenate([q[:3], q[3:7][[1, 2, 3, 0]], q[7:]]))
rows = np.asarray(rows)
assert rows.shape[1] == 32, rows.shape
np.savetxt(out, rows, delimiter=",", fmt="%.6f")
print(f"DONE {bvh.split('/')[-1]} frames={len(rows)} ({len(rows)/30:.0f}s) ik_fps={len(rows)/(time.time()-t0):.0f}")
