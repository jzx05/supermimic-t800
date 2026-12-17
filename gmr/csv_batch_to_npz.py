"""Convert retargeted T800 CSVs to mjlab npz and score each clip's kinematic quality."""
import glob, json, os, sys
import mujoco, numpy as np, torch
from mjlab.scripts.csv_to_npz import MotionLoader, T800_JOINT_NAMES

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
xml = "/root/rivermind-data/mjlab_research/src/mjlab/asset_zoo/robots/engineai_t800/xmls/t800.xml"
m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
mid, half = (lo + hi) / 2, (hi - lo) / 2
slo, shi = mid - 0.9 * half, mid + 0.9 * half  # soft limits used by the env
foot = [g for g in range(m.ngeom) if "foot" in m.geom(g).name]
report = {}
for csv in sorted(glob.glob(f"{src}/*.csv")):
  name = os.path.basename(csv)[:-4]
  ml = MotionLoader(motion_file=csv, joint_names=T800_JOINT_NAMES, input_fps=30, output_fps=50, device="cuda:0")
  jp = ml.motion_dof_poss.cpu().numpy()
  np.savez(f"{dst}/{name}.npz", fps=[50], joint_names=ml.joint_names, joint_pos=jp,
           joint_vel=ml.motion_dof_vels.cpu().numpy(), root_pos_w=ml.motion_base_poss.cpu().numpy(),
           root_quat_w=ml.motion_base_rots.cpu().numpy(), root_lin_vel_w=ml.motion_base_lin_vels.cpu().numpy(),
           root_ang_vel_w=ml.motion_base_ang_vels.cpu().numpy())
  rp, rq = ml.motion_base_poss.cpu().numpy(), ml.motion_base_rots.cpu().numpy()
  out_soft = ((jp < slo - 1e-3) | (jp > shi + 1e-3)).any(1).mean()
  selfc = 0; footz = []
  for t in range(0, len(jp), 5):
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = rp[t], rq[t], jp[t]; mujoco.mj_forward(m, d)
    footz.append(min(d.geom_xpos[g][2] for g in foot))
    selfc += any(m.geom_bodyid[c.geom1] and m.geom_bodyid[c.geom2] and -c.dist > 0.02 for c in d.contact[:d.ncon])
  footz = np.array(footz)
  report[name] = dict(
    seconds=round(len(jp) / 50, 1),
    frac_beyond_soft_limit=round(float(out_soft), 3),
    frac_selfcollide_2cm=round(selfc / len(footz), 3),
    foot_z_p1=round(float(np.percentile(footz, 1)), 3),
    frac_feet_airborne_15cm=round(float((footz > 0.15).mean()), 3),
    root_z_min=round(float(rp[:, 2].min()), 3),
    max_joint_vel=round(float(np.abs(ml.motion_dof_vels.cpu().numpy()).max()), 1),
  )
  print(name, report[name], flush=True)
json.dump(report, open(f"{dst}/quality.json", "w"), indent=1)
