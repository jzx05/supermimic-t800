"""Evaluate a SuperMimic checkpoint in the real simulator.

A) full-clip: play cfg (no push/obs noise), all envs start at frame 0, run whole clip.
B) robustness: training cfg (DR, pushes, random starts), count falls per episode.
C) world-model accuracy: open-loop WM rollout vs sim over 1/8/32 steps.
"""
import argparse, json, time
import mjlab.tasks  # noqa
import torch, wandb
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
import supermimic.tasks  # noqa
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td

p = argparse.ArgumentParser()
p.add_argument("--task", default="SuperMimic-GenCoord-G1")
p.add_argument("--wandb-path", required=True)
p.add_argument("--ckpt-dir", required=True)
p.add_argument("--motion-file", required=True)
p.add_argument("--mode", choices=["full", "robust"], required=True)
p.add_argument("--num-envs", type=int, default=32)
p.add_argument("--steps", type=int, default=1500)
a = p.parse_args()
dev = "cuda:0"
FAIL = ["anchor_pos", "anchor_ori"]
MET = ["error_anchor_pos", "error_anchor_rot", "error_body_pos", "error_body_rot", "error_joint_pos", "error_joint_vel"]

rcfg = load_runner_cfg(wandb.Api().run(a.wandb_path).config)
env_cfg = load_env_cfg(a.task, play=(a.mode == "full"))
env_cfg.scene.num_envs = a.num_envs
env_cfg.commands["motion"].motion_file = a.motion_file
if a.mode == "robust":
  env_cfg.commands["motion"].sampling_mode = "uniform"
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=dev))
wm = build_world_model(rcfg, env, dev)
wm.load_bundle(torch.load(f"{a.ckpt_dir}/world_model.pt", map_location=dev)); wm.dynamics.eval()
actor = build_actor(rcfg, wm, dev)
actor.load_state_dict(torch.load(f"{a.ckpt_dir}/actor.pt", map_location=dev)); actor.eval()
R = wm.representation
cmd = env.unwrapped.command_manager.get_term("motion"); motion = cmd.motion
tm = env.unwrapped.termination_manager
specs = [ts for ts in actor.task_specs if rcfg.slot_mix.get(ts.name, 0) > 0]

def act(obs):
  fs = obs["full_state"].to(dev)
  rep, aux = R.represent(fs), R.extract_aux_state(fs)
  ctx = wm.sim_context.read(env.unwrapped)
  sensor = R.compute_actor_sensor(rep, ctx, aux_state=aux, sim_actor_obs=None, noisy=False)
  goals = {ts.name: ts.extract_training_goal(motion, cmd.time_steps, aux) for ts in specs}
  return actor(build_actor_obs_td(goals, sensor.unsqueeze(1))), fs, ctx

N, T = a.num_envs, motion.time_step_total
out = {"mode": a.mode, "num_envs": N, "clip_frames": T}
with torch.inference_mode():
  obs, _ = env.reset()
  if a.mode == "full":
    fell = torch.zeros(N, dtype=torch.bool, device=dev)
    fell_at = torch.full((N,), -1, device=dev)
    sums = {m: 0.0 for m in MET}; cnt = 0
    t0 = time.time()
    for t in range(T - 1):
      actions, _, _ = act(obs)
      obs, _, dones, _ = env.step(actions)
      f = torch.zeros(N, dtype=torch.bool, device=dev)
      for n in FAIL: f |= tm.get_term(n).bool()
      new = f & ~fell; fell_at[new] = t; fell |= f
      alive = ~fell
      if alive.any():
        for m in MET: sums[m] += cmd.metrics[m][alive].mean().item()
        cnt += 1
      if bool(tm.get_term("motion_end").any()): break
    out.update(steps_run=t + 1, sim_seconds=(t + 1) * env.unwrapped.step_dt,
               completed_without_fall=int((~fell).sum()), fall_frames=fell_at[fell].tolist(),
               mean_metrics_while_alive={m: sums[m] / max(cnt, 1) for m in MET},
               wall_s=time.time() - t0)
  else:
    ep_fail = ep_ok = 0; sums = {m: 0.0 for m in MET}
    H = [1, 8, 32]; buf_s, buf_a, buf_c, buf_d = [], [], [], []
    for t in range(a.steps):
      actions, fs, ctx = act(obs)
      if t < 64: buf_s.append(fs.clone()); buf_a.append(actions.clone()); buf_c.append(ctx.clone())
      obs, _, dones, _ = env.step(actions)
      if t < 64: buf_d.append(dones.bool().to(dev).clone())
      f = torch.zeros(N, dtype=torch.bool, device=dev)
      for n in FAIL: f |= tm.get_term(n).bool()
      d = dones.bool().to(dev)
      ep_fail += int((d & f).sum()); ep_ok += int((d & ~f).sum())
      for m in MET: sums[m] += cmd.metrics[m].mean().item()
    out.update(steps=a.steps, episodes_ended=ep_fail + ep_ok, episodes_fell=ep_fail,
               fall_rate_per_1000_steps_per_env=1000 * ep_fail / (N * a.steps),
               mean_metrics={m: sums[m] / a.steps for m in MET})
    # world-model open-loop accuracy (start after warmup step 16, skip envs that reset)
    S = torch.stack(buf_s, 1); A = torch.stack(buf_a, 1); D = torch.stack(buf_d, 1)
    s0 = 16; wm_err = {}
    rep = R.represent(S[:, s0]); aux = R.extract_aux_state(S[:, s0]); ctx = buf_c[s0]
    for k in range(1, 33):
      aux, rep = wm.dynamics(rep, A[:, s0 + k - 1], aux, ctx)
      if k in H:
        ok = ~D[:, s0:s0 + k].any(1)
        gt = S[:, s0 + k]; gr, ga = R.represent(gt), R.extract_aux_state(gt)
        pos_p, _, _, _ = R.world_frame_bodies(aux, rep); pos_g, _, _, _ = R.world_frame_bodies(ga, gr)
        nj = R.num_joints
        wm_err[f"h{k}"] = dict(
          valid_envs=int(ok.sum()),
          root_pos_err_m=(aux[ok, :3] - ga[ok, :3]).norm(dim=-1).mean().item(),
          body_pos_err_m=(pos_p[ok] - pos_g[ok]).norm(dim=-1).mean().item(),
          joint_pos_err_rad=(rep[ok, 10:10 + nj] - gr[ok, 10:10 + nj]).abs().mean().item())
    out["world_model_open_loop"] = wm_err
print("RESULT_JSON " + json.dumps(out))
env.close()
