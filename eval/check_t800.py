"""Sanity-check the T800 mjlab env: build it, hold default pose with PD, render the reference clip."""
import sys
import mjlab.tasks  # noqa
import numpy as np, torch, mediapy as media
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.scene import Scene
from mjlab.sim import Simulation, SimulationCfg
from mjlab.viewer import ViewerConfig
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
motion_file, out = sys.argv[1], sys.argv[2]
dev = "cuda:0"
cfg = load_env_cfg("Mjlab-Tracking-Flat-EngineAI-T800", play=True)
cfg.scene.num_envs = 1; cfg.commands["motion"].motion_file = motion_file
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev)); uw = env.unwrapped
robot = uw.scene["robot"]
print("joints:", len(robot.joint_names), robot.joint_names[:3], "...", robot.joint_names[-2:])
print("obs dims:", {k: v.shape for k, v in env.get_observations().items()})
vc = lambda: ViewerConfig(height=480, width=640, origin_type=ViewerConfig.OriginType.ASSET_ROOT,
                          entity_name="robot", distance=3.5, elevation=-10.0, azimuth=135)
rr = OffscreenRenderer(model=uw.sim.mj_model, cfg=vc(), scene=uw.scene); rr.initialize()
# 1) PD hold at default pose (zero action), from motion frame 0
heights, frames_hold = [], []
with torch.inference_mode():
  env.reset()
  for t in range(150):
    env.step(torch.zeros(1, env.num_actions, device=dev))
    heights.append(robot.data.root_link_pos_w[0, 2].item())
    if t % 2 == 0:
      rr.update(uw.sim.data); frames_hold.append(rr.render().copy())
print("PD-hold root z: start %.3f  1s %.3f  3s %.3f  min %.3f" % (heights[0], heights[49], heights[-1], min(heights)))
# 2) kinematic playback of reference clip
ref = Scene(cfg.scene, device=dev); m = ref.compile()
sim = Simulation(num_envs=1, cfg=SimulationCfg(), model=m, device=dev); ref.initialize(sim.mj_model, sim.model, sim.data)
r2 = OffscreenRenderer(model=sim.mj_model, cfg=vc(), scene=ref); r2.initialize()
d = np.load(motion_file); R = ref["robot"]
rp, rq, jp = (torch.tensor(d[k], dtype=torch.float32, device=dev) for k in ("root_pos_w", "root_quat_w", "joint_pos"))
frames = []
for i in range(len(rp)):
  R.write_root_link_pose_to_sim(torch.cat([rp[i:i+1], rq[i:i+1]], 1)); R.write_joint_position_to_sim(jp[i:i+1]); sim.forward()
  r2.update(sim.data); frames.append(r2.render().copy())
media.write_video(out, frames, fps=50)
media.write_video(out.replace(".mp4", "_pdhold.mp4"), frames_hold, fps=25)
media.write_image(out.replace(".mp4", "_grid.png"), np.concatenate([np.concatenate([frames[i] for i in (0, 250, 500)], 1), np.concatenate([frames[i] for i in (650, 800, 1000)], 1)], 0)[::2, ::2])
print("WROTE", out)
