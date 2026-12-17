"""Side-by-side video: trained policy in MuJoCo (left) vs reference motion (right)."""
import argparse
import mjlab.tasks  # noqa
import numpy as np, torch, wandb, mediapy as media
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.scene import Scene
from mjlab.sim import Simulation, SimulationCfg
from mjlab.viewer import ViewerConfig
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
import supermimic.tasks  # noqa
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td

p = argparse.ArgumentParser()
p.add_argument("--task", default="SuperMimic-GenCoord-G1")
p.add_argument("--wandb-path", required=True); p.add_argument("--ckpt-dir", required=True)
p.add_argument("--motion-file", required=True); p.add_argument("--out", required=True)
p.add_argument("--seconds", type=float, default=30.0); p.add_argument("--start-frame", type=int, default=0)
a = p.parse_args(); dev = "cuda:0"

rcfg = load_runner_cfg(wandb.Api().run(a.wandb_path).config)
cfg = load_env_cfg(a.task, play=True); cfg.scene.num_envs = 1
cfg.commands["motion"].motion_file = a.motion_file
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev))
wm = build_world_model(rcfg, env, dev)
wm.load_bundle(torch.load(f"{a.ckpt_dir}/world_model.pt", map_location=dev))
actor = build_actor(rcfg, wm, dev); actor.load_state_dict(torch.load(f"{a.ckpt_dir}/actor.pt", map_location=dev)); actor.eval()
R = wm.representation; cmd = env.unwrapped.command_manager.get_term("motion"); motion = cmd.motion
specs = [ts for ts in actor.task_specs if rcfg.slot_mix.get(ts.name, 0) > 0]

vc = lambda: ViewerConfig(height=480, width=640, origin_type=ViewerConfig.OriginType.ASSET_ROOT,
                          entity_name="robot", distance=3.0, elevation=-10.0, azimuth=135)
uw = env.unwrapped
r_pol = OffscreenRenderer(model=uw.sim.mj_model, cfg=vc(), scene=uw.scene); r_pol.initialize()
ref_scene = Scene(cfg.scene, device=dev); ref_model = ref_scene.compile()
ref_sim = Simulation(num_envs=1, cfg=SimulationCfg(), model=ref_model, device=dev)
ref_scene.initialize(ref_sim.mj_model, ref_sim.model, ref_sim.data)
r_ref = OffscreenRenderer(model=ref_sim.mj_model, cfg=vc(), scene=ref_scene); r_ref.initialize()
robot_ref = ref_scene["robot"]
d = np.load(a.motion_file)
rp, rq, jp = (torch.tensor(d[k], dtype=torch.float32, device=dev) for k in ("root_pos_w", "root_quat_w", "joint_pos"))

frames = []; n = int(a.seconds / uw.step_dt)
with torch.inference_mode():
  obs, _ = env.reset()
  for i in range(n):
    t = int(cmd.time_steps[0])
    r_pol.update(uw.sim.data); left = r_pol.render().copy()
    robot_ref.write_root_link_pose_to_sim(torch.cat([rp[t:t+1], rq[t:t+1]], 1))
    robot_ref.write_joint_position_to_sim(jp[t:t+1]); ref_sim.forward()
    r_ref.update(ref_sim.data); right = r_ref.render().copy()
    frames.append(np.concatenate([left, right], axis=1))
    fs = obs["full_state"].to(dev); rep, aux = R.represent(fs), R.extract_aux_state(fs)
    ctx = wm.sim_context.read(uw)
    sensor = R.compute_actor_sensor(rep, ctx, aux_state=aux, sim_actor_obs=None, noisy=False)
    goals = {ts.name: ts.extract_training_goal(motion, cmd.time_steps, aux) for ts in specs}
    obs, _, _, _ = env.step(actor(build_actor_obs_td(goals, sensor.unsqueeze(1))))
media.write_video(a.out, frames, fps=round(1 / uw.step_dt))
print("WROTE", a.out, len(frames), "frames")
